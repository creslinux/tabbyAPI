"""Tests for how the API process handles errors and the death of the EngineCore process."""

import asyncio
import multiprocessing as mp
from types import SimpleNamespace

import pytest

pytest.importorskip("exllamav3")

from backends.exllamav3.mp_engine import MPExllamaV3Container  # noqa: E402
from common.errors import GrammarParseError  # noqa: E402
from common.health import HealthManager  # noqa: E402
from common.sampling import BaseSamplerRequest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_health():
    HealthManager.issues.clear()
    yield
    HealthManager.issues.clear()


class Engine:
    """A loaded container wired to real pipes, with the test acting as the engine process."""

    def __init__(self):
        self.cmd_rx, cmd_tx = mp.Pipe(duplex=False)
        res_rx, self.res_tx = mp.Pipe(duplex=False)
        c = MPExllamaV3Container.__new__(MPExllamaV3Container)
        c.loaded = True
        c.hf_model = SimpleNamespace(add_bos_token=lambda: False, eos_tokens=lambda: [2])
        c.tokenizer = SimpleNamespace(eos_token_id=2)
        c.encode_tokens = lambda *a, **k: [1, 2, 3]
        c.bos_token_id = None
        c.eos_token_id_list = [2]
        c.max_seq_len = 1024
        c.reasoning = False
        c.reasoning_end_token = None
        c.active_job_ids = {}
        c._queues = {}
        c._cmd_tx = cmd_tx
        c._res_rx = res_rx
        c._proc = None
        c._loop = asyncio.get_running_loop()
        self.reads = 0
        on_msg = c._on_engine_msg

        def counted():
            self.reads += 1
            on_msg()

        c._loop.add_reader(res_rx.fileno(), counted)
        self.container = c

    def request(self, request_id="r"):
        return asyncio.ensure_future(
            self.container.generate(request_id, "hi", BaseSamplerRequest())
        )

    async def started(self, count=1):
        """Wait until `count` requests have reached the engine's command pipe."""
        for _ in range(count):
            assert await asyncio.to_thread(self.cmd_rx.poll, 5)
            assert self.cmd_rx.recv()[0] == "enqueue"

    def die(self):
        self.cmd_rx.close()
        self.res_tx.close()


def error(request_id, error_type, message):
    return {
        "req_id": request_id,
        "stage": "error",
        "eos": True,
        "error_type": error_type,
        "error_msg": message,
    }


def run(test):
    async def main():
        await asyncio.wait_for(test(Engine()), 20)

    asyncio.run(main())


def test_engine_error_reaches_the_client_and_stays_contained():
    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("batch", [error("r", "ValueError", "bad job")]))
        with pytest.raises(RuntimeError, match="ValueError: bad job"):
            await task
        assert engine.container.loaded
        assert not HealthManager.issues

    run(test)


def test_error_behind_queued_text_reaches_the_client():
    async def test(engine):
        task = engine.request()
        await engine.started()
        text = {"req_id": "r", "stage": "streaming", "eos": False, "text": "a", "token_ids": [5]}
        engine.res_tx.send(("batch", [text, error("r", "ValueError", "bad job")]))
        with pytest.raises(RuntimeError, match="ValueError: bad job"):
            await task

    run(test)


def test_request_errors_keep_their_type():
    """The endpoints answer 400 for these by type, so they must survive the process boundary."""

    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("batch", [error("r", "GrammarParseError", "bad schema")]))
        with pytest.raises(GrammarParseError, match="^bad schema$"):
            await task

    run(test)


def test_engine_death_fails_requests_and_marks_unhealthy():
    async def test(engine):
        tasks = [engine.request("a"), engine.request("b")]
        await engine.started(2)
        engine.die()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            assert isinstance(result, RuntimeError) and "EngineCore" in str(result)
        await asyncio.sleep(0.2)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        # A closed pipe stays readable, so a reader left in place would spin
        assert engine.reads == 1
        with pytest.raises(RuntimeError, match="not loaded"):
            await engine.request("c")
        assert not engine.container._queues and not engine.container.active_job_ids

    run(test)


def test_fatal_message_marks_unhealthy_with_the_cause():
    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("fatal", "RuntimeError: CUDA out of memory\nTraceback: ..."))
        engine.die()
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            await task
        await asyncio.sleep(0.2)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        description = HealthManager.issues[0].description
        assert "CUDA out of memory" in description and "Traceback" not in description

    run(test)


def test_death_noticed_first_by_a_send():
    async def test(engine):
        engine.container._loop.remove_reader(engine.container._res_rx.fileno())
        engine.die()
        with pytest.raises(RuntimeError, match="EngineCore"):
            await engine.request()
        await asyncio.sleep(0)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        assert not engine.container._queues and not engine.container.active_job_ids

    run(test)


def test_unload_after_death_and_normal_unload():
    async def test(engine):
        engine.die()
        await asyncio.sleep(0.2)
        await engine.container.unload()
        assert len(HealthManager.issues) == 1

        HealthManager.issues.clear()
        other = Engine()
        await other.container.unload()
        other.die()
        await asyncio.sleep(0.2)
        assert not HealthManager.issues

    run(test)

import asyncio
import threading

import pytest
import torch

from bananamilkshakes.serving.qwen3_server import (
    APIError,
    Qwen3ServingConfig,
    VirtualModel,
    _Job,
    _Server,
)


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(token - 1) for token in ids if token > 0)

    def convert_tokens_to_ids(self, token):
        return -1


class Model:
    class Config:
        eos_token_id = 0

    config = Config()


class Session:
    def __init__(self):
        self._tokenizer = Tokenizer()
        self._model = Model()
        self.device = torch.device("cpu")
        self.context_limit = 64
        self.active_modules = ()
        self.started = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.fail_next = False
        self.seen = []
        self.reset_count = 0
        self.closed = False

    def reset(self):
        self.reset_count += 1

    def replace_active_modules(self, modules):
        self.active_modules = tuple(modules)

    def generate(self, input_ids, *, max_new_tokens, on_token, cancel_event, **kwargs):
        self.seen.append(tuple(input_ids[0].tolist()))
        if self.block:
            self.started.set()
            self.release.wait(timeout=5)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("fixture generation error")
        output = []
        for token in (ord("x") + 1, ord("y") + 1)[:max_new_tokens]:
            if cancel_event.is_set():
                break
            output.append(token)
            on_token(token)
        return torch.tensor([output], dtype=torch.long)

    def close(self):
        self.closed = True


def make_job(loop, *, prompt, stream=False):
    job = _Job(
        request_id=prompt,
        model=VirtualModel("base"),
        mode="completion",
        input_ids=[ord(prompt) + 1],
        max_tokens=4,
        temperature=0,
        top_p=1,
        stop=(),
        stream=stream,
        include_usage=False,
        loop=loop,
    )
    job.done = loop.create_future()
    return job


def test_fifo_queue_capacity_and_queued_cancellation():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            queue_capacity=1,
        )
        session = Session()
        session.block = True
        server = _Server(config, session)
        await server.start()
        loop = asyncio.get_running_loop()
        first, queued = make_job(loop, prompt="a"), make_job(loop, prompt="b")
        await server.admit(first)
        await asyncio.to_thread(session.started.wait, 2)
        await server.admit(queued)
        with pytest.raises(APIError, match="queue is full"):
            await server.admit(make_job(loop, prompt="c"))
        queued.cancel.set()  # disconnected while waiting in FIFO queue
        session.release.set()
        assert (await first.done)["text"] == "xy"
        with pytest.raises(APIError, match="cancelled before execution"):
            await queued.done
        assert session.seen == [(ord("a") + 1,)]
        await server.stop()
        assert session.closed

    asyncio.run(scenario())


def test_fifo_admission_executes_in_arrival_order():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            queue_capacity=2,
        )
        session = Session()
        session.block = True
        server = _Server(config, session)
        await server.start()
        loop = asyncio.get_running_loop()
        first, second = make_job(loop, prompt="a"), make_job(loop, prompt="b")
        await server.admit(first)
        await asyncio.to_thread(session.started.wait, 2)
        await server.admit(second)
        session.release.set()
        await first.done
        await second.done
        assert session.seen == [(ord("a") + 1,), (ord("b") + 1,)]
        await server.stop()

    asyncio.run(scenario())


def test_active_cancellation_exception_recovery_and_shutdown():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f", modules={}, models=(VirtualModel("base"),)
        )
        session = Session()
        session.block = True
        server = _Server(config, session)
        await server.start()
        loop = asyncio.get_running_loop()
        active = make_job(loop, prompt="a")
        await server.admit(active)
        await asyncio.to_thread(session.started.wait, 2)
        active.cancel.set()
        session.release.set()
        assert (await active.done)["generated_ids"] == []

        session.block = False
        session.fail_next = True
        failed = make_job(loop, prompt="b")
        await server.admit(failed)
        with pytest.raises(RuntimeError, match="fixture generation error"):
            await failed.done
        recovered = make_job(loop, prompt="c")
        await server.admit(recovered)
        assert (await recovered.done)["text"] == "xy"
        assert session.reset_count >= 6
        await server.stop()
        assert session.closed

    asyncio.run(scenario())


def test_shutdown_waits_for_active_generation_to_stop():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f", modules={}, models=(VirtualModel("base"),)
        )
        session = Session()
        session.block = True
        server = _Server(config, session)
        await server.start()
        job = make_job(asyncio.get_running_loop(), prompt="a")
        await server.admit(job)
        await asyncio.to_thread(session.started.wait, 2)
        stop = asyncio.create_task(server.stop())
        await asyncio.sleep(0.02)
        assert not stop.done()
        session.release.set()
        await stop
        assert (await job.done)["generated_ids"] == []
        assert session.closed

    asyncio.run(scenario())

import asyncio
import threading

import pytest
import torch

from bananamilkshakes.serving.qwen3_server import (
    Qwen3ServingConfig,
    VirtualModel,
    _Job,
    _Server,
    _within_batch_limits,
)


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join(chr(token) for token in ids)

    def convert_tokens_to_ids(self, token):
        return -1


class Model:
    class Config:
        eos_token_id = 0

    config = Config()


class Session:
    def __init__(self, identity, trace, gate=None):
        self.identity = identity
        self.trace = trace
        self._tokenizer = Tokenizer()
        self._model = Model()
        self.device = torch.device("cpu")
        self.context_limit = 32
        self.active_modules = ()
        self._generation = 0
        self.closed = False
        self.gate = gate

    def replace_active_modules(self, modules):
        self.active_modules = tuple(modules)

    def start_generation(self, input_ids, **kwargs):
        self.trace.append(("prefill", self.identity, self.active_modules))

    def stage_generation(self, input_ids, **kwargs):
        self.trace.append(("stage", self.identity, self.active_modules))
        self._generation = 0

    def advance_generation(self):
        from bananamilkshakes.runtime.qwen3_inference import GenerationStep

        self.trace.append(("advance", self.identity, self.active_modules))
        self._generation += 1
        if self.identity == 0 and self._generation == 1 and self.gate:
            self.gate[0].set()
            self.gate[1].wait(timeout=5)
        return GenerationStep(
            ord("a") + self.identity,
            self._generation == 2,
            "length" if self._generation == 2 else None,
        )

    def close(self):
        self.closed = True


class Residency:
    def __init__(self, trace, model, gate=None):
        self.trace = trace
        self.model = model
        self.gate = gate
        self.sessions = []

    def create_session(self):
        session = Session(len(self.sessions), self.trace, self.gate)
        session._model = self.model
        self.sessions.append(session)
        return session


class RootSession:
    def __init__(self):
        self.trace = []
        self._tokenizer = Tokenizer()
        self._model = Model()
        self.gate = None
        self._residency = Residency(self.trace, self._model, self.gate)
        self.context_limit = 32
        self.active_modules = ()
        self.foundation_identity = {}
        self.foundation_fingerprint = "fixture"
        self.closed = False

    def list_loaded_modules(self):
        return ()

    def close(self):
        self.closed = True


def make_job(loop, request_id):
    job = _Job(
        request_id=request_id,
        model=VirtualModel("base"),
        mode="completion",
        input_ids=[1],
        max_tokens=2,
        temperature=0,
        top_p=1,
        stop=(),
        stream=False,
        include_usage=False,
        loop=loop,
    )
    job.done = loop.create_future()
    return job


def test_batch_size_is_separate_from_session_admission_limit():
    with pytest.raises(ValueError, match="Session and aggregate token limits"):
        Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=2,
            max_batch_size=3,
        )
    assert (
        Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=4,
            max_batch_size=4,
        ).max_batch_size
        == 4
    )


def test_cached_batch_limits_bound_positions_padding_and_staging_payload():
    key = (None,) * 8 + (True, "decode", None, object, None, 128)
    config = Qwen3ServingConfig(
        foundation_path="/f",
        modules={},
        models=(VirtualModel("base"),),
        max_active_sessions=2,
        max_batch_size=2,
        max_batch_cache_token_positions=32,
        max_batch_cache_padding_fraction=0.25,
        max_batch_cache_staging_bytes=20224,
        enable_variable_length_cached_batching=True,
    )
    assert _within_batch_limits(config, key, [8, 16])
    assert not _within_batch_limits(
        Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=2,
            max_batch_size=2,
            max_batch_cache_staging_bytes=20223,
            enable_variable_length_cached_batching=True,
        ),
        key,
        [8, 16],
    )


def test_variable_length_cached_batching_requires_explicit_server_opt_in():
    from bananamilkshakes.serving.qwen3_server import _within_batch_limits

    key = (None,) * 8 + (True, "decode", None, object, None, 128)
    config = Qwen3ServingConfig(
        foundation_path="/f",
        modules={},
        models=(VirtualModel("base"),),
        max_active_sessions=2,
        max_batch_size=2,
    )
    assert not _within_batch_limits(config, key, [8, 16])
    assert _within_batch_limits(config, key, [8, 8])
    enabled = Qwen3ServingConfig(
        foundation_path="/f",
        modules={},
        models=(VirtualModel("base"),),
        max_active_sessions=2,
        max_batch_size=2,
        enable_variable_length_cached_batching=True,
    )
    assert _within_batch_limits(enabled, key, [8, 16])


def test_server_interleaves_independent_sessions_round_robin():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=3,
        )
        root = RootSession()
        server = _Server(config, root)
        await server.start()
        loop = asyncio.get_running_loop()
        jobs = [make_job(loop, f"r{index}") for index in range(3)]
        for job in jobs:
            await server.admit(job)
        results = await asyncio.gather(*(job.done for job in jobs))
        assert [result["text"] for result in results] == ["aa", "bb", "cc"]
        advances = [item[1] for item in root.trace if item[0] == "advance"]
        assert advances == [0, 1, 2, 0, 1, 2]
        assert len({id(session._model) for session in root._residency.sessions}) == 1
        assert all(session.closed for session in root._residency.sessions)
        await server.stop()

    asyncio.run(scenario())


def test_active_cancellation_does_not_cancel_other_session():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=2,
        )
        root = RootSession()
        root.gate = (threading.Event(), threading.Event())
        root._residency.gate = root.gate
        server = _Server(config, root)
        await server.start()
        loop = asyncio.get_running_loop()
        cancelled, survivor = make_job(loop, "cancel"), make_job(loop, "keep")
        await server.admit(cancelled)
        await server.admit(survivor)
        assert await asyncio.to_thread(root.gate[0].wait, 3)
        cancelled.cancel.set()
        root.gate[1].set()
        cancelled_result, survivor_result = await asyncio.gather(
            cancelled.done, survivor.done
        )
        assert survivor_result["completion_tokens"] == 2
        assert cancelled_result["completion_tokens"] <= 1
        await server.stop()

    asyncio.run(scenario())


def test_slow_stream_is_bounded_and_does_not_block_another_session():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=2,
            stream_buffer_tokens=1,
            stream_backpressure_timeout_seconds=0.01,
        )
        root = RootSession()
        root._tokenizer.decode = lambda ids, **kwargs: "".join(
            chr(token) + " " for token in ids
        )
        server = _Server(config, root)
        await server.start()
        loop = asyncio.get_running_loop()
        slow, other = make_job(loop, "slow"), make_job(loop, "other")
        slow.stream = True
        await server.admit(slow)
        await server.admit(other)
        result = await asyncio.wait_for(other.done, timeout=3)
        assert result["completion_tokens"] == 2
        await asyncio.wait_for(slow.done, timeout=3)
        assert server.reserved_tokens == 0
        await server.stop()

    asyncio.run(scenario())


def test_active_session_limit_keeps_later_request_waiting():
    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=1,
        )
        root = RootSession()
        root.gate = (threading.Event(), threading.Event())
        root._residency.gate = root.gate
        server = _Server(config, root)
        await server.start()
        loop = asyncio.get_running_loop()
        first, second = make_job(loop, "first"), make_job(loop, "second")
        await server.admit(first)
        assert await asyncio.to_thread(root.gate[0].wait, 3)
        await server.admit(second)
        assert len(root._residency.sessions) == 1
        root.gate[1].set()
        await asyncio.gather(first.done, second.done)
        assert len(root._residency.sessions) == 2
        await server.stop()

    asyncio.run(scenario())


def test_equal_composition_jobs_use_batched_worker_path(monkeypatch):
    from bananamilkshakes.runtime.qwen3_inference import GenerationStep

    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=2,
            max_batch_size=2,
        )
        root = RootSession()
        server = _Server(config, root)
        calls = []

        def prefill(sessions, _events):
            calls.append(("prefill", tuple(item.identity for item in sessions)))
            return (True,) * len(sessions)

        def advance(sessions, _events):
            calls.append(("advance", tuple(item.identity for item in sessions)))
            steps = []
            for session in sessions:
                session._generation += 1
                steps.append(
                    GenerationStep(ord("a") + session.identity, True, "length")
                )
            return tuple(steps)

        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching.batch_compatibility_key",
            lambda session: session.active_modules,
        )
        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching._batch_sequence_length",
            lambda session: 1,
        )
        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching.prefill_sessions", prefill
        )
        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching.advance_generation_batch", advance
        )
        await server.start()
        loop = asyncio.get_running_loop()
        jobs = [make_job(loop, f"batch-{index}") for index in range(2)]
        for job in jobs:
            await server.admit(job)
        results = await asyncio.gather(*(job.done for job in jobs))
        assert [result["text"] for result in results] == ["a", "b"]
        assert calls == [("prefill", (0, 1)), ("advance", (0, 1))]
        await server.stop()

    asyncio.run(scenario())


def test_prefill_scheduler_respects_padding_limits_without_skipping_leader(monkeypatch):
    from types import SimpleNamespace

    async def scenario():
        config = Qwen3ServingConfig(
            foundation_path="/f",
            modules={},
            models=(VirtualModel("base"),),
            max_active_sessions=3,
            max_batch_size=3,
            max_batch_token_positions=24,
            max_batch_padding_fraction=0.4,
        )
        server = _Server(config, RootSession())
        lengths = {0: 2, 1: 10, 2: 3}
        selected = []

        def prefill(sessions, _events):
            selected.append(tuple(session.identity for session in sessions))
            return (True,) * len(sessions)

        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching.batch_compatibility_key",
            lambda _session: ("same",),
        )
        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching._batch_sequence_length",
            lambda session: lengths[session.identity],
        )
        monkeypatch.setattr(
            "bananamilkshakes.runtime.qwen3_batching.prefill_sessions", prefill
        )
        loop = asyncio.get_running_loop()
        jobs = [make_job(loop, f"padding-{index}") for index in range(3)]
        for index, job in enumerate(jobs):
            job.session = SimpleNamespace(identity=index)
            job.prefill_pending = True
        active = list(jobs)
        await server._run_prefill_batch(active, 0)
        assert selected == [(0, 1)]  # 20 positions, padding fraction 0.4
        assert jobs[2].prefill_pending

        # A long leader still runs alone if no peer fits its padded budget.
        lengths[2] = 100
        await server._run_prefill_batch(active, 2)
        assert selected[-1] == (2,)

    asyncio.run(scenario())

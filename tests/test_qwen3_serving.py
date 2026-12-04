import json
from types import SimpleNamespace

import pytest
import torch
from starlette.testclient import TestClient

from bananamilkshakes.serving.qwen3_server import (
    Qwen3ServingConfig,
    VirtualModel,
    create_app,
)


class Tokenizer:
    chat_template = "local-fixture"

    def apply_chat_template(self, messages, **kwargs):
        value = "|".join(
            message["role"] + ":" + message["content"] for message in messages
        )
        return torch.tensor([[ord(char) + 1 for char in value]], dtype=torch.long)

    def encode(self, text, **kwargs):
        return [ord(char) + 1 for char in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(value - 1) for value in ids if value > 0)

    def convert_tokens_to_ids(self, token):
        return -1


class FakeModel:
    class Config:
        eos_token_id = 0

    config = Config()


class FakeSession:
    def __init__(self, *, gate=None):
        self._tokenizer = Tokenizer()
        self._model = FakeModel()
        self.device = torch.device("cpu")
        self._context_limit = 4096
        self.busy = False
        self.active_modules = ()
        self.history = []
        self.seen = []
        self.closed = False
        self.gate = gate
        self.foundation_loads = 1
        self.foundation_identity = {"fixture": "/not-exposed"}
        self.foundation_fingerprint = "f" * 64
        self.loaded = {"assistant", "math"}
        self.load_calls = []
        self.fail_load = False
        self.records = {
            "assistant": SimpleNamespace(
                module_id="assistant",
                format=1,
                fingerprint="a" * 64,
                parents=(),
                targets=("model.layers.3.mlp.down_proj",),
                parameter_count=3,
                tensor_payload_bytes=12,
                dtype=torch.float32,
                device=torch.device("cpu"),
                active=False,
            ),
            "math": SimpleNamespace(
                module_id="math",
                format=2,
                fingerprint="m" * 64,
                parents=(("assistant", "a" * 64),),
                targets=("model.layers.3.mlp.down_proj",),
                parameter_count=3,
                tensor_payload_bytes=12,
                dtype=torch.float32,
                device=torch.device("cpu"),
                active=False,
            ),
        }

    def list_loaded_modules(self):
        return tuple(self.records[module_id] for module_id in sorted(self.loaded))

    def load_module(self, path, *, module_id, expected_fingerprint=None):
        self.load_calls.append(module_id)
        if self.fail_load:
            raise ValueError("fixture load failure")
        if (
            expected_fingerprint
            and expected_fingerprint != self.records[module_id].fingerprint
        ):
            raise ValueError("fingerprint mismatch")
        if any(
            parent not in self.loaded for parent, _ in self.records[module_id].parents
        ):
            raise ValueError("parent not loaded")
        self.loaded.add(module_id)
        return self.records[module_id]

    def unload_module(self, module_id):
        if module_id in self.active_modules:
            raise ValueError("active")
        if any(
            parent == module_id
            for item in self.loaded
            for parent, _ in self.records[item].parents
        ):
            raise ValueError("required parent")
        self.loaded.remove(module_id)

    @property
    def context_limit(self):
        if self.busy:
            raise RuntimeError("session is busy")
        return self._context_limit

    def reset(self):
        self.history.clear()

    def replace_active_modules(self, modules):
        modules = tuple(sorted(modules))
        if any(item not in self.loaded for item in modules):
            raise ValueError("not loaded")
        if "math" in modules and "assistant" not in modules:
            raise ValueError("math requires assistant")
        self.active_modules = modules

    def generate(
        self,
        input_ids,
        *,
        max_new_tokens,
        temperature,
        top_p,
        on_token,
        cancel_event,
        **kwargs,
    ):
        prompt = input_ids[0].tolist()
        self.seen.append((tuple(self.active_modules), tuple(prompt)))
        if self.gate is not None:
            self.gate[0].set()
            self.gate[1].wait(timeout=10)
        answer = (
            "MATH"
            if "math" in self.active_modules
            else "ASSISTANT"
            if "assistant" in self.active_modules
            else "BASE"
        )
        tokens = []
        for char in answer[:max_new_tokens]:
            token = ord(char) + 1
            tokens.append(token)
            self.history.append(token)
            on_token(token)
            if cancel_event.is_set():
                break
        return torch.tensor([tokens], dtype=torch.long)

    def close(self):
        self.closed = True


def make_config(
    *, api_key=None, admin_api_key=None, capacity=4, max_tokens=16, use_cache=False
):
    return Qwen3ServingConfig(
        foundation_path="/fixture/foundation",
        modules={"assistant": "/fixture/a", "math": "/fixture/m"},
        models=(
            VirtualModel("qwen3-base", ()),
            VirtualModel("qwen3-assistant", ("assistant",)),
            VirtualModel(
                "qwen3-assistant-math",
                ("assistant", "math"),
                "experimental_mechanical_interoperability_only",
            ),
        ),
        queue_capacity=capacity,
        use_cache=use_cache,
        max_generation_tokens=max_tokens,
        api_key=api_key,
        admin_api_key=admin_api_key,
        module_qualification={
            "assistant": "production_selected",
            "math": "experimental_step_750_mechanical_interoperability_only",
        },
    )


def test_cached_serving_is_an_explicit_opt_in():
    assert make_config().use_cache is False
    assert make_config(use_cache=True).use_cache is True
    with pytest.raises(ValueError, match="use_cache must be a boolean"):
        make_config(use_cache="true")


def request_body(model="qwen3-assistant", **extra):
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0,
        "max_tokens": 12,
        **extra,
    }


def parse_sse(response):
    events = []
    for line in response.iter_lines():
        if line.startswith("data: ") and line != "data: [DONE]":
            events.append(json.loads(line[6:]))
    return events


def test_model_discovery_and_health():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        models = client.get("/v1/models").json()
        assert [row["id"] for row in models["data"]] == [
            "qwen3-base",
            "qwen3-assistant",
            "qwen3-assistant-math",
        ]
        assert models["data"][2]["qualification_status"].startswith("experimental")
        assert client.get("/health").json()["worker"] == "single"
    assert session.closed


def test_chat_and_raw_completion_schemas_and_usage():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        chat = client.post("/v1/chat/completions", json=request_body())
        body = chat.json()
        assert chat.status_code == 200 and chat.headers["x-request-id"].startswith(
            "req_"
        )
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"] == {
            "role": "assistant",
            "content": "ASSISTANT",
        }
        assert body["choices"][0]["finish_reason"] == "length"
        assert body["usage"] == {
            "prompt_tokens": len(session.seen[-1][1]),
            "completion_tokens": 9,
            "total_tokens": len(session.seen[-1][1]) + 9,
        }

        raw = client.post(
            "/v1/completions",
            json={
                "model": "qwen3-base",
                "prompt": "Hello",
                "temperature": 0,
                "max_tokens": 8,
            },
        ).json()
        assert raw["object"] == "text_completion"
        assert raw["choices"][0]["text"] == "BASE"


def test_stream_matches_non_stream_and_reports_usage():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        body = request_body()
        expected = client.post("/v1/chat/completions", json=body).json()["choices"][0][
            "message"
        ]["content"]
        response = client.post(
            "/v1/chat/completions",
            json={**body, "stream": True, "stream_options": {"include_usage": True}},
        )
        raw = response.text
        events = parse_sse(response)
        assert "data: [DONE]" in raw
        deltas = [event["choices"][0]["delta"].get("content", "") for event in events]
        assert "".join(deltas) == expected
        assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert events[-1]["usage"]["completion_tokens"] == 9

        raw_body = {
            "model": "qwen3-base",
            "prompt": "Hello",
            "temperature": 0,
            "max_tokens": 8,
        }
        raw_text = client.post("/v1/completions", json=raw_body).json()["choices"][0][
            "text"
        ]
        with client.stream(
            "POST", "/v1/completions", json={**raw_body, "stream": True}
        ) as raw_response:
            raw_events = parse_sse(raw_response)
        assert "".join(event["choices"][0]["text"] for event in raw_events) == raw_text

        stopped = client.post(
            "/v1/chat/completions",
            json={**body, "stream": True, "stop": "SS"},
        )
        stop_events = parse_sse(stopped)
        stop_text = "".join(
            event["choices"][0]["delta"].get("content", "") for event in stop_events
        )
        assert stop_text == "A"
        assert stop_events[-1]["choices"][0]["finish_reason"] == "stop"


def test_sequential_compositions_are_isolated_and_foundation_is_resident():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        answers = []
        for model in (
            "qwen3-base",
            "qwen3-assistant",
            "qwen3-assistant-math",
            "qwen3-base",
        ):
            answers.append(
                client.post("/v1/chat/completions", json=request_body(model)).json()[
                    "choices"
                ][0]["message"]["content"]
            )
        assert answers == ["BASE", "ASSISTANT", "MATH", "BASE"]
        prompts = [prompt for _, prompt in session.seen]
        assert prompts[0] == prompts[1] == prompts[2] == prompts[3]
        assert session.foundation_loads == 1
        assert session.active_modules == ()


def test_auth_validation_unknown_models_and_unsupported_fields():
    session = FakeSession()
    with TestClient(create_app(make_config(api_key="secret"), session)) as client:
        assert client.get("/v1/models").status_code == 401
        headers = {"authorization": "Bearer secret"}
        assert client.get("/v1/models", headers=headers).status_code == 200
        unknown = client.post(
            "/v1/chat/completions", headers=headers, json=request_body("unknown")
        )
        assert unknown.status_code == 404
        unsupported = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={**request_body(), "tools": []},
        )
        assert unsupported.status_code == 400
        assert "Unsupported request field" in unsupported.json()["error"]["message"]
        invalid_sampling = client.post(
            "/v1/completions",
            headers=headers,
            json={"model": "qwen3-base", "prompt": "x", "temperature": True},
        )
        assert invalid_sampling.status_code == 400


def test_request_body_size_limit_and_malformed_chat_fields():
    config = Qwen3ServingConfig(
        foundation_path="/fixture/foundation",
        modules={"assistant": "/fixture/a", "math": "/fixture/m"},
        models=(VirtualModel("qwen3-base"),),
        max_request_bytes=80,
    )
    with TestClient(create_app(config, FakeSession())) as client:
        oversized = client.post(
            "/v1/chat/completions",
            json={
                **request_body(),
                "messages": [{"role": "user", "content": "x" * 200}],
            },
        )
        assert oversized.status_code == 413
        malformed = client.post(
            "/v1/chat/completions",
            json={"model": "qwen3-base", "messages": [{"role": [], "content": "x"}]},
        )
        assert malformed.status_code == 400


def test_context_overflow_dependency_and_stop_sequence():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        dependency = client.post(
            "/v1/chat/completions", json=request_body("qwen3-assistant-math")
        )
        assert dependency.status_code == 200
        assert session.active_modules == ()

        context = client.post(
            "/v1/completions",
            json={"model": "qwen3-base", "prompt": "x" * 4090, "max_tokens": 12},
        )
        assert context.status_code == 400

        stopped = client.post(
            "/v1/chat/completions", json={**request_body(), "stop": "SS"}
        ).json()
        assert stopped["choices"][0]["message"]["content"] == "A"
        assert stopped["choices"][0]["finish_reason"] == "stop"


def test_stream_disconnect_cancels_active_request_and_worker_recovers():
    import threading

    entered, release = threading.Event(), threading.Event()
    session = FakeSession(gate=(entered, release))
    app = create_app(make_config(), session)
    client = TestClient(app)
    server = app.state.qwen3_server

    def release_when_cancelled():
        assert entered.wait(timeout=5)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = server.active_job
            if job is not None and job.cancel.wait(timeout=0.05):
                release.set()
                return
        release.set()

    import time

    releaser = threading.Thread(target=release_when_cancelled)
    releaser.start()
    with client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={**request_body(), "stream": True},
        ) as response:
            assert response.status_code == 200
            assert next(response.iter_lines()).startswith("data: ")
        recovered = client.post(
            "/v1/chat/completions", json={**request_body(), "max_tokens": 4}
        )
        assert recovered.status_code == 200
    releaser.join(timeout=5)
    assert not releaser.is_alive()
    assert session.active_modules == ()


def test_remote_bind_requires_authentication_or_explicit_override():
    from bananamilkshakes.serving.qwen3_server import require_remote_auth

    with pytest.raises(ValueError, match="requires an API key"):
        require_remote_auth("0.0.0.0", None, False)
    require_remote_auth("0.0.0.0", "configured", False)
    require_remote_auth("0.0.0.0", None, True)
    require_remote_auth("127.0.0.1", None, False)


def test_invalid_registered_dependency_rejects_app_startup():
    config = Qwen3ServingConfig(
        foundation_path="/fixture/foundation",
        modules={"assistant": "/fixture/a", "math": "/fixture/m"},
        models=(
            VirtualModel("qwen3-base"),
            VirtualModel("invalid-math-only", ("math",)),
        ),
    )
    session = FakeSession()
    with pytest.raises(ValueError, match="math requires assistant"):
        create_app(config, session)
    assert session.active_modules == ()


def test_request_validation_does_not_read_busy_session_state():
    from bananamilkshakes.serving.qwen3_server import _request_values, _Server

    session = FakeSession()
    server = _Server(make_config(), session)
    session.busy = True
    model, ids, *_ = _request_values(request_body(), "chat", server)
    assert model.model_id == "qwen3-assistant"
    assert len(ids) > 0


def test_stream_decoder_holds_partial_unicode_until_stable():
    from bananamilkshakes.serving.qwen3_server import _TextStream

    class ByteTokenizer:
        def decode(self, ids, **kwargs):
            return "�" if ids == [1] else "𝄞" if ids == [1, 2] else " "

    decoder = _TextStream(ByteTokenizer(), ())
    assert decoder.add(1)[0] == ""
    assert decoder.add(2)[0] == ""
    assert decoder.finish() == "𝄞"

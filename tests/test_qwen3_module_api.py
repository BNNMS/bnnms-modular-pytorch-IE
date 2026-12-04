import concurrent.futures
import json
import threading

from starlette.testclient import TestClient
from test_qwen3_serving import FakeSession, make_config, request_body

from bananamilkshakes.serving.qwen3_server import create_app

ADMIN = {"authorization": "Bearer administrator"}


def test_module_discovery_separates_registration_residency_and_hides_paths():
    session = FakeSession()
    with TestClient(
        create_app(make_config(admin_api_key="administrator"), session)
    ) as client:
        rows = client.get("/v1/modules").json()["data"]
        assert [row["id"] for row in rows] == ["assistant", "math"]
        assistant = client.get("/v1/modules/assistant").json()["data"]
        assert assistant["kind"] == "residual-swiglu"
        assert assistant["loaded"] is True
        assert assistant["parameter_count"] == 3
        assert assistant["tensor_payload_bytes"] == 12
        assert assistant["device"] == "cpu"
        assert "/fixture" not in json.dumps(rows)
        assert (
            "experimental"
            in client.get("/v1/modules/math").json()["data"]["qualification_status"]
        )
        assert client.get("/v1/modules/missing").status_code == 404


def test_admin_auth_is_separate_and_disabled_without_admin_credential():
    with TestClient(
        create_app(
            make_config(api_key="inference", admin_api_key="administrator"),
            FakeSession(),
        )
    ) as client:
        assert (
            client.get(
                "/v1/modules", headers={"authorization": "Bearer inference"}
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/v1/modules/math/unload", headers={"authorization": "Bearer inference"}
            ).status_code
            == 401
        )
        assert (
            client.post("/v1/modules/assistant/unload", headers=ADMIN).status_code
            == 409
        )
    with TestClient(create_app(make_config(), FakeSession())) as client:
        assert client.post("/v1/modules/assistant/load").status_code == 403
        assert (
            client.post(
                "/v1/compositions", json={"id": "new", "modules": []}
            ).status_code
            == 403
        )


def test_load_is_idempotent_unload_and_reload_use_registered_path():
    session = FakeSession()
    with TestClient(
        create_app(make_config(admin_api_key="administrator"), session)
    ) as client:
        assert client.post("/v1/modules/math/load", headers=ADMIN).json()[
            "already_loaded"
        ]
        assert client.post("/v1/modules/math/unload", headers=ADMIN).status_code == 200
        assert client.get("/v1/modules/math").json()["data"]["loaded"] is False
        loaded = client.post("/v1/modules/math/load", headers=ADMIN)
        assert loaded.status_code == 200 and not loaded.json()["already_loaded"]
        assert session.load_calls == ["math"]


def test_composition_registry_and_dynamic_model_discovery():
    with TestClient(
        create_app(make_config(admin_api_key="administrator"), FakeSession())
    ) as client:
        created = client.post(
            "/v1/compositions",
            headers=ADMIN,
            json={"id": "qwen3-custom", "modules": ["math", "assistant"]},
        )
        assert created.status_code == 201
        assert created.json()["modules"] == ["assistant", "math"]
        assert created.json()["qualification_status"] == "experimental_composition"
        assert "qwen3-custom" in [
            row["id"] for row in client.get("/v1/models").json()["data"]
        ]
        assert (
            client.post(
                "/v1/compositions",
                headers=ADMIN,
                json={"id": "qwen3-custom", "modules": []},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/v1/compositions",
                headers=ADMIN,
                json={"id": "qwen3-base", "modules": []},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/v1/compositions",
                headers=ADMIN,
                json={"id": "qwen3-bad", "modules": ["math"]},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/v1/compositions",
                headers=ADMIN,
                json={"id": "qwen3-dupe", "modules": ["assistant", "assistant"]},
            ).status_code
            == 400
        )
        assert (
            client.delete("/v1/compositions/qwen3-base", headers=ADMIN).status_code
            == 409
        )
        assert client.delete("/v1/compositions/qwen3-custom", headers=ADMIN).json()[
            "deleted"
        ]
        assert "qwen3-custom" not in [
            row["id"] for row in client.get("/v1/models").json()["data"]
        ]


def test_request_specific_modules_exact_selection_and_standard_behavior():
    session = FakeSession()
    with TestClient(create_app(make_config(), session)) as client:
        named = client.post(
            "/v1/chat/completions", json=request_body("qwen3-assistant-math")
        ).json()
        explicit = client.post(
            "/v1/chat/completions",
            json=request_body("qwen3-base", modules=["math", "assistant"]),
        ).json()
        assert explicit["model"] == "qwen3-base"
        assert (
            explicit["choices"][0]["message"]["content"]
            == named["choices"][0]["message"]["content"]
            == "MATH"
        )
        base = client.post(
            "/v1/chat/completions", json=request_body("qwen3-base", modules=[])
        ).json()
        assert base["choices"][0]["message"]["content"] == "BASE"
        assert (
            client.post(
                "/v1/chat/completions",
                json=request_body("qwen3-assistant", modules=["assistant"]),
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json=request_body("qwen3-base", modules=["unknown"]),
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/v1/chat/completions",
                json=request_body("qwen3-base", modules=["math"]),
            ).status_code
            == 409
        )


def test_unloaded_composition_rejected_then_foundation_still_works():
    session = FakeSession()
    with TestClient(
        create_app(make_config(admin_api_key="administrator"), session)
    ) as client:
        assert client.post("/v1/modules/math/unload", headers=ADMIN).status_code == 200
        rejected = client.post(
            "/v1/chat/completions", json=request_body("qwen3-assistant-math")
        )
        assert rejected.status_code == 409
        assert (
            client.post(
                "/v1/chat/completions", json=request_body("qwen3-base", modules=[])
            ).status_code
            == 200
        )
        assert client.post("/v1/modules/math/load", headers=ADMIN).status_code == 200


def test_parent_fingerprint_mismatch_is_rejected_before_generation():
    session = FakeSession()
    app = create_app(make_config(), session)
    app.state.qwen3_server.module_info["assistant"]["fingerprint"] = "x" * 64
    with TestClient(app) as client:
        rejected = client.post(
            "/v1/chat/completions",
            json=request_body("qwen3-base", modules=["assistant", "math"]),
        )
        assert rejected.status_code == 409
        assert session.seen == []


def test_module_cannot_unload_while_an_admitted_request_reserves_it():
    entered, release = threading.Event(), threading.Event()
    session = FakeSession(gate=(entered, release))
    app = create_app(make_config(admin_api_key="administrator"), session)
    with TestClient(app) as client, concurrent.futures.ThreadPoolExecutor() as pool:
        future = pool.submit(
            client.post,
            "/v1/chat/completions",
            json=request_body("qwen3-assistant-math"),
        )
        assert entered.wait(timeout=5)
        rejected = client.post("/v1/modules/math/unload", headers=ADMIN)
        assert rejected.status_code == 409
        release.set()
        assert future.result(timeout=10).status_code == 200
    assert app.state.qwen3_server.reservations == {"assistant": 0, "math": 0}


def test_failed_module_load_keeps_registry_and_worker_usable():
    session = FakeSession()
    app = create_app(make_config(admin_api_key="administrator"), session)
    app.state.qwen3_server.module_info["math"]["loaded"] = False
    session.loaded.remove("math")
    session.fail_load = True
    with TestClient(app) as client:
        result = client.post("/v1/modules/math/load", headers=ADMIN)
        assert result.status_code == 409
        assert client.get("/v1/modules/math").json()["data"]["loaded"] is False
        assert (
            client.post(
                "/v1/chat/completions", json=request_body("qwen3-base")
            ).status_code
            == 200
        )

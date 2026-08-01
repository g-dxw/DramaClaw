from __future__ import annotations

import pytest
import respx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from novelvideo import config
from novelvideo.api.routes import model_gateway
from novelvideo.embedding_models import (
    COGNEE_EMBEDDING_MODEL_V1,
    embedding_model_binding_for_new_project,
    embedding_model_for_legacy_project,
    embedding_model_spec,
)
from novelvideo.model_gateway_settings import (
    MODE_NIFFLER,
    build_model_gateway_status,
    get_model_gateway_settings,
    normalize_relay_base_url,
    resolve_niffler_model,
    save_niffler_gateway,
    save_official_newapi_key,
)


def _isolate_ce(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(config, "STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ST_EDITION", "ce")
    monkeypatch.delenv("ST_CONTROL_PLANE_DSN", raising=False)


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(model_gateway.router)
    return TestClient(app)


def _save_niffler(**overrides) -> None:
    payload = {
        "base_url": "http://127.0.0.1:8084/v1",
        "api_key": "sk-niffler-secret",
        "defaults": {"text": "qwen-plus", "video": "video-real"},
        "overrides": {"HERMES_MODEL": "gpt-real", "seedance-2.0": "video-override"},
        "embedding_model": "qwen-embedding",
        "embedding_dimensions": 1024,
        "embedding_batch_size": 12,
    }
    payload.update(overrides)
    save_niffler_gateway(**payload)


def test_niffler_url_normalization_has_one_v1_suffix() -> None:
    assert normalize_relay_base_url("http://localhost:8084") == "http://localhost:8084/v1"
    assert normalize_relay_base_url("http://localhost:8084/v1/") == "http://localhost:8084/v1"
    assert normalize_relay_base_url("http://localhost:8084/v1/v1") == "http://localhost:8084/v1"


def test_niffler_settings_mask_key_and_resolve_override_first(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler()

    status = build_model_gateway_status()

    assert status["mode"] == MODE_NIFFLER
    assert status["effective"]["configured"] is True
    assert status["niffler"]["apiKeyPreview"] == "sk-n...cret"
    assert "sk-niffler-secret" not in str(status)
    assert resolve_niffler_model(category="text", slot="HERMES_MODEL") == "gpt-real"
    assert resolve_niffler_model(category="text", slot="gpt-real") == "gpt-real"
    assert resolve_niffler_model(category="text", slot="OTHER_MODEL") == "qwen-plus"
    assert resolve_niffler_model(category="video", slot="seedance-2.0") == "video-override"
    with pytest.raises(RuntimeError, match="image model is not configured"):
        resolve_niffler_model(category="image", slot="LingShan-G2")


def test_runtime_boundaries_use_real_niffler_model_ids(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler(
        defaults={
            "text": "text-default-real",
            "image": "image-default-real",
            "video": "video-default-real",
            "audio": "audio-default-real",
        },
        overrides={
            "HERMES_MODEL": "hermes-real",
            "LingShan-G2": "image-real",
            "seedance-2.0": "video-real-override",
            "index-tts-2": "tts-real",
        },
    )

    from novelvideo.generators.indextts2_fal import IndexTTS2FalClient
    from novelvideo.generators.video_generator import NewApiVideoGenerator

    assert config.get_newapi_text_model_name("HERMES_MODEL", "DC-hermes-LLM") == "hermes-real"
    assert config._image_provider_config("newapi", model_override="LingShan-G2")["model"] == "image-real"
    video = NewApiVideoGenerator(model="seedance-2.0")
    assert video.model == "seedance-2.0"
    assert video.request_model == "video-real-override"
    assert IndexTTS2FalClient(model="index-tts-2").model == "tts-real"


def test_legacy_official_mode_migrates_to_empty_niffler(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    save_official_newapi_key(api_key="sk-old-relay-key", activate=True)

    settings = get_model_gateway_settings()
    status = build_model_gateway_status()

    assert settings["model_gateway_mode"] == MODE_NIFFLER
    assert "official_newapi_api_key" not in settings
    assert status["niffler"]["configured"] is False
    assert "sk-old-relay-key" not in str(status)


@respx.mock
def test_niffler_models_use_v1_authority_and_catalog_enrichment(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    models_route = respx.get("http://niffler.test/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "real-chat"}, {"id": "real-embed"}]})
    )
    respx.get("http://niffler.test/api/public/model-groups/catalog").mock(
        return_value=Response(
            200,
            json={
                "groups": [
                    {
                        "models": [
                            {
                                "name": "real-embed",
                                "display_name": "Real Embed",
                                "supported_capabilities": ["embedding"],
                                "config": {"model_type": "embedding"},
                                "health": {"status": "healthy"},
                            },
                            {"name": "catalog-only", "supported_capabilities": ["text"]},
                        ]
                    }
                ]
            },
        )
    )

    response = _client().post(
        "/model-gateway/niffler/models",
        json={"baseUrl": "http://niffler.test", "apiKey": "sk-candidate-secret"},
    )

    assert response.status_code == 200
    assert models_route.calls[0].request.headers["authorization"] == "Bearer sk-candidate-secret"
    models = response.json()["data"]["models"]
    assert [item["id"] for item in models] == ["real-chat", "real-embed"]
    assert models[1]["displayName"] == "Real Embed"
    assert models[1]["capabilities"] == ["embedding"]
    assert "sk-candidate-secret" not in response.text


@respx.mock
def test_niffler_catalog_failure_falls_back_to_models(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    respx.get("http://niffler.test/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "manual-capability-model"}]})
    )
    respx.get("http://niffler.test/api/public/model-groups/catalog").mock(
        return_value=Response(503, json={"error": "unavailable"})
    )

    response = _client().post(
        "/model-gateway/niffler/models",
        json={"baseUrl": "http://niffler.test/v1", "apiKey": "sk-secret"},
    )

    assert response.status_code == 200
    assert response.json()["data"]["models"] == [
        {
            "id": "manual-capability-model",
            "displayName": "manual-capability-model",
            "capabilities": [],
            "health": None,
        }
    ]


@respx.mock
def test_blank_key_reuses_saved_key_and_embedding_probe_persists_dimension(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler(embedding_model="", embedding_dimensions=0)
    probe = respx.post("http://127.0.0.1:8084/v1/embeddings").mock(
        return_value=Response(200, json={"data": [{"embedding": [0.0] * 1024}]})
    )

    response = _client().post(
        "/model-gateway/niffler/config",
        json={
            "baseUrl": "http://127.0.0.1:8084/v1",
            "apiKey": "",
            "defaults": {"text": "real-chat"},
            "overrides": {},
            "embedding": {"model": "real-embedding", "dimensions": 0, "batchSize": 8},
        },
    )

    assert response.status_code == 200
    assert probe.calls[0].request.headers["authorization"] == "Bearer sk-niffler-secret"
    data = response.json()["data"]
    assert data["niffler"]["embedding"]["dimensions"] == 1024
    assert data["niffler"]["embedding"]["batchSize"] == 8
    assert "sk-niffler-secret" not in response.text


@respx.mock
def test_niffler_models_prefer_current_session_key_over_saved_key(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler(api_key="sk-stale-configured-key")
    monkeypatch.setattr(model_gateway, "current_niffler_api_key", lambda: "sk-session-active-key")
    models_route = respx.get("http://niffler.test/v1/models").mock(
        return_value=Response(200, json={"data": [{"id": "session-model"}]})
    )
    respx.get("http://niffler.test/api/public/model-groups/catalog").mock(
        return_value=Response(200, json={"groups": []})
    )

    client = _client()
    client.app.dependency_overrides[model_gateway.get_api_user] = lambda: {}
    response = client.post(
        "/model-gateway/niffler/models",
        json={"baseUrl": "http://niffler.test", "apiKey": ""},
    )

    assert response.status_code == 200
    assert models_route.calls[0].request.headers["authorization"] == "Bearer sk-session-active-key"


def test_niffler_embedding_preserves_legacy_1024_binding(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler()

    legacy = embedding_model_spec(COGNEE_EMBEDDING_MODEL_V1, dimensions=1024)
    new_binding = embedding_model_binding_for_new_project()

    assert legacy.gateway == MODE_NIFFLER
    assert legacy.internal_model == COGNEE_EMBEDDING_MODEL_V1
    assert embedding_model_for_legacy_project() == COGNEE_EMBEDDING_MODEL_V1
    assert new_binding.gateway == MODE_NIFFLER
    assert new_binding.internal_model == "qwen-embedding"
    assert new_binding.dimensions == 1024


def test_niffler_embedding_blocks_legacy_binding_when_dimension_changes(monkeypatch, tmp_path) -> None:
    _isolate_ce(monkeypatch, tmp_path)
    _save_niffler(embedding_dimensions=3072)

    with pytest.raises(RuntimeError, match="rebuild is required"):
        embedding_model_spec(COGNEE_EMBEDDING_MODEL_V1, dimensions=1024)

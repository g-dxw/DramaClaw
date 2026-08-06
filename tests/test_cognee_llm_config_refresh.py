"""Cognee refreshes CE/Niffler credentials before project graph access."""

from types import SimpleNamespace


def test_first_ce_gateway_configuration_does_not_require_restart(monkeypatch):
    from novelvideo.cognee import config as nv_config

    monkeypatch.setenv("ST_EDITION", "ce")
    monkeypatch.delenv("ST_CONTROL_PLANE_DSN", raising=False)
    monkeypatch.setattr(nv_config, "_active_gateway_fingerprint", None)
    monkeypatch.setattr(nv_config, "_current_gateway_fingerprint", lambda: "configured")

    assert nv_config.cognee_gateway_restart_required() is False


def test_init_cognee_refreshes_gateway_change_without_restart(monkeypatch):
    from novelvideo.cognee import config as nv_config

    monkeypatch.setenv("ST_EDITION", "ce")
    monkeypatch.delenv("ST_CONTROL_PLANE_DSN", raising=False)
    monkeypatch.setattr(nv_config, "_active_gateway_fingerprint", "old")
    monkeypatch.setattr(nv_config, "_current_gateway_fingerprint", lambda: "new")
    monkeypatch.setattr(nv_config, "COGNEE_AVAILABLE", True)
    monkeypatch.setattr(nv_config, "_resolve_llm_provider", lambda: "newapi")
    monkeypatch.setattr(nv_config, "_resolve_llm_api_key", lambda *_args: "sk-current-user")
    monkeypatch.setattr(nv_config, "_normalize_llm_model", lambda _provider, model: model)
    monkeypatch.setattr(nv_config, "_apply_llm_env", lambda *_args: None)
    monkeypatch.setattr(
        nv_config,
        "_apply_embedding_env",
        lambda *_args: ("openai", "openai/current-embedding", "1024", "sk-current-user"),
    )
    monkeypatch.setattr(nv_config, "_apply_cognee_runtime_defaults", lambda: None)
    monkeypatch.setattr(nv_config, "_patch_cognee_embedding_timeout", lambda: None)
    monkeypatch.setattr(nv_config, "_install_insufficient_credits_log_filter", lambda: None)
    monkeypatch.setattr(nv_config, "_patch_cognee_embedding_gateway", lambda: None)
    monkeypatch.setattr(nv_config, "install_cognee_ladybug_access_patch", lambda: None)
    monkeypatch.setattr(nv_config, "_install_cognee_pipeline_concurrency", lambda: None)
    monkeypatch.setattr(
        "novelvideo.config.get_newapi_text_model_name",
        lambda *_args: "current-user-model",
    )

    class FakeConfig:
        def __getattr__(self, _name):
            return lambda *_args: None

    monkeypatch.setattr(nv_config, "cognee", SimpleNamespace(config=FakeConfig()))

    assert nv_config.cognee_gateway_restart_required() is False
    nv_config.init_cognee()
    assert nv_config._active_gateway_fingerprint == "new"

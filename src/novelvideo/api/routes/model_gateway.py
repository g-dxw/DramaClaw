"""Model gateway configuration endpoints for CE."""

from __future__ import annotations

import os
from typing import Any

import httpx
import logging

from fastapi import APIRouter, HTTPException, Depends, Request
from pydantic import BaseModel, Field

from novelvideo import config as app_config
from novelvideo.model_gateway_settings import (
    build_media_relay_status,
    build_model_gateway_status,
    get_effective_media_relay_config,
    normalize_relay_base_url,
    normalize_api_key,
    get_niffler_settings,
    save_niffler_connection,
    save_niffler_mappings,
    save_niffler_embedding_config,
    save_media_relay_config,
    save_custom_newapi_gateway,
    save_newapi_database_config,
    save_newapi_embedding_model_config,
    save_newapi_media_model_mappings,
    save_newapi_provider_channels,
    get_newapi_provider_channel,
)
from novelvideo.model_gateway_runtime import refresh_model_gateway_runtime
from novelvideo.api.auth import get_api_user, resolve_auth_cookie_from_request
from novelvideo.ports import get_auth_port
from novelvideo.ports.auth_contract import AuthError, AuthFailureReason
from novelvideo.ports.local.auth import current_niffler_api_key
from novelvideo.shared.runtime_env import is_ce_effective
from novelvideo.newapi_provisioner import (
    build_channel_payload,
    build_provisioner_status,
    create_or_reuse_relay_token,
    ensure_newapi_setup,
    ensure_admin_access_token,
    get_provisioner_config,
    mask_token,
    NewApiSetupCredentials,
    require_provisioner_enabled,
    upsert_channel,
    update_provider_channel_credentials,
)

router = APIRouter(prefix="/model-gateway")
logger = logging.getLogger("novelvideo.api.model_gateway")


async def get_model_gateway_user(request: Request) -> dict:
    """Resolve the current user while preserving CE's explicit no-auth mode.

    The production Niffler deployment registers the auth port and requires a
    session. Isolated CE tests and legacy no-auth installs may assemble this
    router without bootstrapping ports; those remain the local single user.
    """
    try:
        return await get_api_user(request)
    except HTTPException as exc:
        auth_required = os.environ.get("DRAMACLAW_AUTH_REQUIRED", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if exc.status_code == 503 and not auth_required:
            return {"id": "local", "user_id": "local", "username": "local", "role": "owner"}
        raise


CUSTOM_MEDIA_MODEL_NAMES = {
    "LingShan-G2",
    "LingShan-NB-2",
    "seedance-1.0-pro-fast",
    "seedance-1.5-pro",
    "seedance-2.0",
    "seedance-2.0-fast",
    "happyhorse-1.0",
    "index-tts-2",
    "LingShan-MU-11",
}
OFFICIAL_ONLY_MEDIA_MODEL_NAMES = {
    "seedance-2.0-value",
    "seedance-2.0-fast-value",
}


def require_ce_gateway_management() -> None:
    """Reject CE-local gateway mutations from an EE-composed process."""
    if not is_ce_effective():
        raise PermissionError("model gateway management is only available in CE")
    require_provisioner_enabled()


class NifflerConnectionBody(BaseModel):
    base_url: str = Field(default="", alias="baseUrl")
    api_key: str | None = Field(default=None, alias="apiKey")


class NifflerEmbeddingBody(BaseModel):
    model: str = ""
    dimensions: int = 0
    batch_size: int = Field(default=10, alias="batchSize")


class NifflerConfigBody(NifflerConnectionBody):
    defaults: dict[str, str] = Field(default_factory=dict)
    overrides: dict[str, str] = Field(default_factory=dict)
    embedding: NifflerEmbeddingBody | None = None


class NifflerMappingsBody(BaseModel):
    defaults: dict[str, str] = Field(default_factory=dict)
    overrides: dict[str, str] = Field(default_factory=dict)


class NifflerEmbeddingProbeBody(NifflerConnectionBody):
    model: str


class NifflerApiKeySelectBody(BaseModel):
    key_id: str = Field(alias="keyId")


class MediaRelayConfigBody(BaseModel):
    provider: str = "aliyun_oss"
    ttl_seconds: int = Field(default=1800, alias="ttlSeconds")
    endpoint: str | None = None
    bucket: str | None = None
    access_key_id: str | None = Field(default=None, alias="accessKeyId")
    access_key_secret: str | None = Field(default=None, alias="accessKeySecret")
    cloud_name: str | None = Field(default=None, alias="cloudName")
    cloudinary_api_key: str | None = Field(default=None, alias="apiKey")
    cloudinary_api_secret: str | None = Field(default=None, alias="apiSecret")
    cloudinary_folder: str | None = Field(default=None, alias="apiFolder")


class NewApiDatabaseBody(BaseModel):
    sql_dsn: str | None = Field(default=None, alias="sqlDsn")
    sqlite_path: str | None = Field(default=None, alias="sqlitePath")
    admin_username: str | None = Field(default=None, alias="adminUsername")


class NewApiInitBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    setup_username: str | None = Field(default=None, alias="setupUsername")
    setup_password: str | None = Field(default=None, alias="setupPassword")
    setup_confirm_password: str | None = Field(
        default=None, alias="setupConfirmPassword"
    )
    token_name: str | None = Field(default=None, alias="tokenName")
    group: str = "default"
    unlimited_quota: bool = Field(default=True, alias="unlimitedQuota")
    remain_quota: int = Field(default=0, alias="remainQuota")
    expired_time: int = Field(default=-1, alias="expiredTime")
    reuse_existing: bool = Field(default=True, alias="reuseExisting")


class CreateChannelBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    provider: str = "ali"
    type: int | None = None
    name: str | None = None
    upstream_key: str | None = Field(default=None, alias="upstreamKey")
    model_mapping: dict[str, str] = Field(alias="modelMapping")
    group: str = "default"
    priority: int = 0
    weight: int = 0
    base_url: str | None = Field(default=None, alias="baseUrl")
    test_model: str | None = Field(default=None, alias="testModel")


class ChannelSpec(BaseModel):
    provider: str = "ali"
    type: int | None = None
    name: str | None = None
    upstream_key: str | None = Field(default=None, alias="upstreamKey")
    model_mapping: dict[str, str] = Field(alias="modelMapping")
    group: str = "default"
    priority: int = 0
    weight: int = 0
    base_url: str | None = Field(default=None, alias="baseUrl")
    test_model: str | None = Field(default=None, alias="testModel")


class CreateChannelsBatchBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    channels: list[ChannelSpec] = Field(min_length=1)


class ProviderChannelConfigBody(BaseModel):
    provider: str
    upstream_key: str | None = Field(default=None, alias="upstreamKey")
    base_url: str | None = Field(default=None, alias="baseUrl")


class SaveProviderChannelsBody(BaseModel):
    channels: list[ProviderChannelConfigBody] = Field(default_factory=list)


class SyncProviderChannelBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    provider: str
    upstream_key: str | None = Field(default=None, alias="upstreamKey")
    base_url: str | None = Field(default=None, alias="baseUrl")


class MediaModelConfigBody(BaseModel):
    provider: str
    upstream_model: str | None = Field(default=None, alias="upstreamModel")


class SaveMediaModelsBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    models: dict[str, MediaModelConfigBody] = Field(default_factory=dict)


class SaveEmbeddingModelBody(BaseModel):
    new_api_base_url: str | None = Field(default=None, alias="newApiBaseUrl")
    database: NewApiDatabaseBody | None = None
    provider: str
    upstream_model: str = Field(alias="upstreamModel")
    dimension: int
    batch_size: int | None = Field(default=None, alias="batchSize")
    send_dimensions: bool = Field(default=True, alias="sendDimensions")


def _permission_error(exc: PermissionError) -> HTTPException:
    return HTTPException(status_code=403, detail=str(exc))


def require_ce_settings_management() -> None:
    if not is_ce_effective():
        raise PermissionError("model gateway management is only available in CE")


def _niffler_credentials(body: NifflerConnectionBody, session_api_key: str = "") -> tuple[str, str]:
    saved = get_niffler_settings()
    base_url = normalize_relay_base_url(body.base_url or saved["baseUrl"])
    api_key = (
        normalize_api_key(body.api_key)
        or normalize_api_key(session_api_key)
        or normalize_api_key(current_niffler_api_key())
        or str(saved["apiKey"])
    )
    if not base_url:
        raise ValueError("baseUrl is required")
    if not api_key:
        raise ValueError("apiKey is required")
    return base_url, api_key


async def _fetch_niffler_runnable_models(
    base_url: str, api_key: str
) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
        response = await client.get(f"{base_url}/models", headers=headers)
        response.raise_for_status()
        payload = response.json()
        raw_models = payload.get("data", []) if isinstance(payload, dict) else []
        models: dict[str, dict[str, Any]] = {}
        for item in raw_models if isinstance(raw_models, list) else []:
            if not isinstance(item, dict):
                continue
            model_id = str(item.get("id") or item.get("name") or "").strip()
            if model_id:
                models[model_id] = {
                    "id": model_id,
                    "displayName": str(item.get("display_name") or item.get("name") or model_id),
                    "capabilities": [],
                    "health": None,
                }
    return sorted(models.values(), key=lambda item: item["id"].lower())


async def _fetch_niffler_models(base_url: str, api_key: str) -> list[dict[str, Any]]:
    runnable_models = await _fetch_niffler_runnable_models(base_url, api_key)
    models = {item["id"]: item for item in runnable_models}
    async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
        public_base = base_url[:-3] if base_url.endswith("/v1") else base_url
        try:
            catalog_response = await client.get(
                f"{public_base}/api/public/model-groups/catalog"
            )
            catalog_response.raise_for_status()
            groups = catalog_response.json().get("groups", [])
            for group in groups if isinstance(groups, list) else []:
                if not isinstance(group, dict):
                    continue
                for item in group.get("models", []) if isinstance(group.get("models"), list) else []:
                    if not isinstance(item, dict):
                        continue
                    model_id = str(item.get("name") or item.get("id") or "").strip()
                    if model_id not in models:
                        continue
                    capabilities = item.get("supported_capabilities")
                    config = item.get("config") if isinstance(item.get("config"), dict) else {}
                    normalized_capabilities = (
                        [str(value) for value in capabilities]
                        if isinstance(capabilities, list)
                        else []
                    )
                    model_type = str(config.get("model_type") or "").strip()
                    if model_type and model_type not in normalized_capabilities:
                        normalized_capabilities.append(model_type)
                    models[model_id].update(
                        {
                            "displayName": str(item.get("display_name") or model_id),
                            "capabilities": normalized_capabilities,
                            "health": item.get("health"),
                        }
                    )
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
    return sorted(models.values(), key=lambda item: item["id"].lower())


def _normalize_niffler_available_models(
    raw_models: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    for item in raw_models:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("name") or item.get("id") or "").strip()
        if not model_id:
            continue
        raw_capabilities = item.get("supported_capabilities")
        if isinstance(raw_capabilities, list):
            capabilities = [
                str(value).strip() for value in raw_capabilities if str(value).strip()
            ]
        elif isinstance(raw_capabilities, dict):
            capabilities = [
                str(name).strip()
                for name, enabled in raw_capabilities.items()
                if enabled and str(name).strip()
            ]
        else:
            capabilities = []
        config = item.get("config") if isinstance(item.get("config"), dict) else {}
        model_type = str(config.get("model_type") or "").strip()
        if model_type and model_type not in capabilities:
            capabilities.append(model_type)
        models[model_id] = {
            "id": model_id,
            "displayName": str(item.get("display_name") or model_id),
            "capabilities": capabilities,
            "health": item.get("health"),
        }
    return sorted(models.values(), key=lambda item: item["id"].lower())


def _merge_niffler_runnable_and_available_models(
    runnable_models: list[dict[str, Any]],
    available_models: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    runnable_by_id = {model["id"]: model for model in runnable_models}
    runtime_filtered_capabilities = {
        "text",
        "chat",
        "completion",
        "llm",
        "vision",
        "multimodal",
        "vl",
        "image",
        "image_generation",
        "image-generation",
        "image_edit",
        "image-edit",
    }
    runtime_unfiltered_capabilities = {
        "embedding",
        "embeddings",
        "text_embedding",
        "text-embedding",
        "video",
        "video_generation",
        "video-generation",
        "audio",
        "tts",
        "speech",
        "music",
        "rerank",
        "reranking",
    }
    merged = []
    for metadata in available_models:
        capabilities = {
            str(value).strip().lower()
            for value in metadata.get("capabilities") or []
            if str(value).strip()
        }
        if capabilities & runtime_filtered_capabilities:
            requires_runtime_filter = True
        elif capabilities & runtime_unfiltered_capabilities:
            requires_runtime_filter = False
        else:
            # Accessory-only or capability-less models are treated as text.
            requires_runtime_filter = True
        runnable = runnable_by_id.get(metadata["id"])
        if requires_runtime_filter and runnable is None:
            continue
        merged.append(
            {
                **metadata,
                "health": metadata.get("health")
                or (runnable.get("health") if runnable else None),
            }
        )
    return sorted(merged, key=lambda item: item["id"].lower())


async def _probe_niffler_embedding(base_url: str, api_key: str, model: str) -> int:
    clean_model = str(model or "").strip()
    if not clean_model:
        raise ValueError("model is required")
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        response = await client.post(
            f"{base_url}/embeddings",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": clean_model, "input": ["DramaClaw embedding compatibility probe"]},
        )
        response.raise_for_status()
        payload = response.json()
    data = payload.get("data", []) if isinstance(payload, dict) else []
    vector = data[0].get("embedding", []) if data and isinstance(data[0], dict) else []
    if not isinstance(vector, list) or not vector:
        raise ValueError("embedding response did not contain a vector")
    return len(vector)


def _niffler_embedding_probe_error(exc: httpx.HTTPStatusError) -> str:
    if exc.response.status_code == 403:
        return (
            "Niffler embedding probe failed: HTTP 403; "
            "the current Niffler API key or user group must allow "
            "openai:embedding and the selected embedding model"
        )
    return f"Niffler embedding probe failed: HTTP {exc.response.status_code}"


def _get_provisioner_config_from_request(
    new_api_base_url: str | None,
    database: NewApiDatabaseBody | None,
):
    return get_provisioner_config(
        new_api_base_url,
        sql_dsn=database.sql_dsn if database else None,
        sqlite_path=database.sqlite_path if database else None,
        admin_username=database.admin_username if database else None,
    )


def _save_request_database_config(
    cfg,
    database: NewApiDatabaseBody | None,
) -> None:
    if database is None:
        return
    save_newapi_database_config(
        sql_dsn=cfg.sql_dsn,
        sqlite_path=cfg.sqlite_path,
        admin_username=cfg.admin_username,
    )


def _setup_credentials_from_request(body: NewApiInitBody) -> NewApiSetupCredentials:
    username = (body.setup_username or "").strip()
    if not username and body.database and body.database.admin_username:
        username = body.database.admin_username.strip()
    return NewApiSetupCredentials(
        username=username,
        password=body.setup_password or "",
        confirm_password=body.setup_confirm_password or "",
        self_use_mode_enabled=True,
        demo_site_enabled=False,
    )


def _build_channel_payload_from_spec(
    spec: ChannelSpec | CreateChannelBody,
) -> dict[str, Any]:
    saved_channel = get_newapi_provider_channel(spec.provider) or {}
    return build_channel_payload(
        provider=spec.provider,
        channel_type=spec.type,
        name=spec.name,
        upstream_key=spec.upstream_key or saved_channel.get("upstreamKey", ""),
        model_mapping=spec.model_mapping,
        group=spec.group,
        priority=spec.priority,
        weight=spec.weight,
        base_url=spec.base_url or saved_channel.get("baseUrl", ""),
        test_model=spec.test_model,
    )


def _build_media_model_channel_specs(
    models: dict[str, MediaModelConfigBody],
) -> tuple[list[ChannelSpec], dict[str, dict[str, str]]]:
    if not models:
        raise ValueError("models must be a non-empty JSON object")

    grouped: dict[str, dict[str, str]] = {}
    normalized: dict[str, dict[str, str]] = {}
    for raw_model, item in models.items():
        model = str(raw_model or "").strip()
        if not model:
            raise ValueError("models contains an empty model name")
        if model in OFFICIAL_ONLY_MEDIA_MODEL_NAMES:
            raise ValueError(f"media model {model} is official-channel only")
        if model not in CUSTOM_MEDIA_MODEL_NAMES:
            raise ValueError(f"unsupported media model: {model}")
        provider = str(item.provider or "").strip().lower()
        if not provider:
            raise ValueError(f"provider is required for media model {model}")
        upstream_model = (item.upstream_model or "").strip() or model
        grouped.setdefault(provider, {})[model] = upstream_model
        normalized[model] = {
            "provider": provider,
            "upstreamModel": "" if upstream_model == model else upstream_model,
        }

    specs = [
        ChannelSpec(provider=provider, modelMapping=mapping)
        for provider, mapping in grouped.items()
    ]
    return specs, normalized


def _build_embedding_model_channel_spec(
    body: SaveEmbeddingModelBody,
) -> tuple[ChannelSpec, dict[str, Any]]:
    provider = str(body.provider or "").strip().lower()
    upstream_model = str(body.upstream_model or "").strip()
    dimension = int(body.dimension)
    batch_size = int(body.batch_size or 0)
    if not provider:
        raise ValueError("provider is required for embedding model")
    if not upstream_model:
        raise ValueError("upstreamModel is required for embedding model")
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    if body.batch_size is not None and batch_size <= 0:
        raise ValueError("batchSize must be positive")
    normalized = {
        "provider": provider,
        "upstreamModel": upstream_model,
        "dimension": dimension,
        # Kept in the response/config schema for compatibility with older
        # clients. Runtime request behavior is controlled by the internal
        # EmbeddingModelSpec, not by this user-supplied field.
        "sendDimensions": True,
        "internalModel": "DC-cognee-embedding",
    }
    if batch_size > 0:
        normalized["batchSize"] = batch_size
    return (
        ChannelSpec(
            provider=provider,
            modelMapping={"DC-cognee-embedding": upstream_model},
        ),
        normalized,
    )


def _mask_sent_channel_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **payload,
        "channel": {
            **payload["channel"],
            "key": mask_token(payload["channel"]["key"]),
        },
    }


def _media_relay_status() -> dict[str, Any]:
    return build_media_relay_status(
        env_provider=app_config.MEDIA_RELAY_PROVIDER,
        env_ttl_seconds=app_config.MEDIA_RELAY_TTL_SECONDS,
        env_endpoint=app_config.OSS_RELAY_ENDPOINT,
        env_bucket=app_config.OSS_RELAY_BUCKET,
        env_access_key_id=app_config.OSS_RELAY_AK,
        env_access_key_secret=app_config.OSS_RELAY_SK,
        env_cloud_name=app_config.CLOUDINARY_RELAY_CLOUD_NAME,
        env_cloudinary_api_key=app_config.CLOUDINARY_RELAY_API_KEY,
        env_cloudinary_api_secret=app_config.CLOUDINARY_RELAY_API_SECRET,
        env_cloudinary_folder=app_config.CLOUDINARY_RELAY_FOLDER,
    )


@router.get("/config")
async def get_model_gateway_config(user: dict = Depends(get_model_gateway_user)) -> dict[str, Any]:
    return {
        "ok": True,
        "data": {
            **build_model_gateway_status(
                official_base_url=app_config.OFFICIAL_NEWAPI_BASE_URL,
                official_api_key=app_config.NEWAPI_API_KEY,
            ),
            "provisioner": build_provisioner_status(),
            "mediaRelay": _media_relay_status(),
        },
    }


@router.post("/niffler/models")
async def list_niffler_models(
    body: NifflerConnectionBody,
    request: Request,
    user: dict = Depends(get_model_gateway_user),
) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        base_url, api_key = _niffler_credentials(body, session_api_key=str(user.get("niffler_api_key") or ""))
        cookie = resolve_auth_cookie_from_request(request)
        niffler_user_id = str(user.get("niffler_user_id") or "").strip()
        if cookie and niffler_user_id:
            runnable_models = await _fetch_niffler_runnable_models(base_url, api_key)
            raw_models = await get_auth_port().list_niffler_available_models(
                cookie, niffler_user_id
            )
            available_models = _normalize_niffler_available_models(raw_models)
            models = _merge_niffler_runnable_and_available_models(
                runnable_models, available_models
            )
        else:
            models = await _fetch_niffler_models(base_url, api_key)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except AuthError as exc:
        status = 424 if exc.reason in {AuthFailureReason.REVOKED, AuthFailureReason.EXPIRED} else 401
        raise HTTPException(
            status_code=status, detail=exc.detail or "Niffler session is invalid"
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Niffler model discovery failed: HTTP {exc.response.status_code}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Niffler connection failed: {exc}") from exc
    return {"ok": True, "data": {"baseUrl": base_url, "models": models}}


@router.get("/niffler/api-keys")
async def list_niffler_api_keys(request: Request, user: dict = Depends(get_api_user)) -> dict[str, Any]:
    cookie = resolve_auth_cookie_from_request(request)
    if not cookie or not user.get("niffler_user_id"):
        raise HTTPException(status_code=401, detail="Niffler session required")
    try:
        keys = await get_auth_port().list_niffler_api_keys(cookie, str(user["niffler_user_id"]))
        keys = [key for key in keys if str(key.get("status") or "").strip().lower() == "active"]
    except AuthError as exc:
        status = 424 if exc.reason in {AuthFailureReason.REVOKED, AuthFailureReason.EXPIRED} else 401
        raise HTTPException(status_code=status, detail=exc.detail or "Niffler session is invalid") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Niffler API key query failed: HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Niffler API key service unavailable") from exc
    except Exception as exc:
        logger.exception("Niffler API key query failed unexpectedly")
        raise HTTPException(status_code=502, detail=f"Niffler API key query failed ({type(exc).__name__})") from exc
    return {"ok": True, "data": {"keys": keys}}


@router.post("/niffler/api-keys/select")
async def select_niffler_api_key(body: NifflerApiKeySelectBody, request: Request, user: dict = Depends(get_api_user)) -> dict[str, Any]:
    cookie = resolve_auth_cookie_from_request(request)
    key_id = body.key_id.strip()
    if not cookie or not user.get("niffler_user_id"):
        raise HTTPException(status_code=401, detail="Niffler session required")
    if not key_id:
        raise HTTPException(status_code=400, detail="keyId is required")
    try:
        selected = await get_auth_port().select_niffler_api_key(cookie, str(user["niffler_user_id"]), key_id)
        runtime = refresh_model_gateway_runtime()
    except AuthError as exc:
        status = 424 if exc.reason in {AuthFailureReason.REVOKED, AuthFailureReason.EXPIRED} else 401
        raise HTTPException(status_code=status, detail=exc.detail or "Niffler session is invalid") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Niffler API key selection failed: HTTP {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Niffler API key service unavailable") from exc
    except Exception as exc:
        logger.exception("Niffler API key selection failed unexpectedly")
        raise HTTPException(status_code=502, detail="Niffler API key selection failed") from exc
    return {"ok": True, "data": {"selected": selected, "config": build_model_gateway_status()}, "runtime": runtime}


@router.post("/niffler/embedding/probe")
async def probe_niffler_embedding(body: NifflerEmbeddingProbeBody, user: dict = Depends(get_model_gateway_user)) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        base_url, api_key = _niffler_credentials(body, session_api_key=str(user.get("niffler_api_key") or ""))
        dimensions = await _probe_niffler_embedding(base_url, api_key, body.model)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=_niffler_embedding_probe_error(exc),
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Niffler connection failed: {exc}") from exc
    return {
        "ok": True,
        "data": {
            "model": body.model.strip(),
            "dimensions": dimensions,
            "legacyCompatible": dimensions == 1024,
        },
    }


def _niffler_user_id(user: dict[str, Any]) -> str:
    return str(user.get("niffler_user_id") or user.get("user_id") or user.get("id") or "")


@router.post("/niffler/connection")
async def save_niffler_connection_config(
    body: NifflerConnectionBody,
    user: dict = Depends(get_model_gateway_user),
) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        base_url, api_key = _niffler_credentials(
            body,
            session_api_key=str(user.get("niffler_api_key") or ""),
        )
        save_niffler_connection(
            base_url=base_url,
            api_key=api_key,
            activate=True,
            user_id=_niffler_user_id(user),
        )
        runtime = refresh_model_gateway_runtime()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "data": build_model_gateway_status(), "runtime": runtime}


@router.post("/niffler/mappings")
async def save_niffler_mappings_config(
    body: NifflerMappingsBody,
    user: dict = Depends(get_model_gateway_user),
) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        save_niffler_mappings(
            defaults=body.defaults,
            overrides=body.overrides,
            activate=True,
            user_id=_niffler_user_id(user),
        )
        runtime = refresh_model_gateway_runtime()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "data": build_model_gateway_status(), "runtime": runtime}


@router.post("/niffler/embedding/config")
async def save_niffler_embedding_configuration(
    body: NifflerEmbeddingBody,
    user: dict = Depends(get_model_gateway_user),
) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        save_niffler_embedding_config(
            model=body.model,
            dimensions=body.dimensions,
            batch_size=body.batch_size,
            activate=True,
            user_id=_niffler_user_id(user),
        )
        runtime = refresh_model_gateway_runtime()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "data": build_model_gateway_status(), "runtime": runtime}


@router.post("/niffler/config")
async def save_niffler_config(body: NifflerConfigBody, user: dict = Depends(get_model_gateway_user)) -> dict[str, Any]:
    try:
        require_ce_settings_management()
        base_url, api_key = _niffler_credentials(body, session_api_key=str(user.get("niffler_api_key") or ""))
        save_niffler_connection(
            base_url=base_url,
            api_key=api_key,
            activate=True,
            user_id=_niffler_user_id(user),
        )
        save_niffler_mappings(
            defaults=body.defaults,
            overrides=body.overrides,
            activate=True,
            user_id=_niffler_user_id(user),
        )
        if body.embedding is not None and body.embedding.model.strip() and body.embedding.dimensions > 0:
            save_niffler_embedding_config(
                model=body.embedding.model,
                dimensions=body.embedding.dimensions,
                batch_size=body.embedding.batch_size,
                activate=True,
                user_id=_niffler_user_id(user),
            )
        runtime = refresh_model_gateway_runtime()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Niffler connection failed: {exc}") from exc
    return {
        "ok": True,
        "data": build_model_gateway_status(),
        "runtime": runtime,
    }


@router.post("/media-relay/config")
async def save_media_relay_settings(body: MediaRelayConfigBody) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    provider = body.provider.strip().lower()
    if provider not in {"aliyun_oss", "cloudinary"}:
        raise HTTPException(status_code=400, detail="unsupported media relay provider")
    if body.ttl_seconds <= 0:
        raise HTTPException(status_code=400, detail="ttlSeconds must be positive")
    current = get_effective_media_relay_config(
        env_provider=app_config.MEDIA_RELAY_PROVIDER,
        env_ttl_seconds=app_config.MEDIA_RELAY_TTL_SECONDS,
        env_endpoint=app_config.OSS_RELAY_ENDPOINT,
        env_bucket=app_config.OSS_RELAY_BUCKET,
        env_access_key_id=app_config.OSS_RELAY_AK,
        env_access_key_secret=app_config.OSS_RELAY_SK,
        env_cloud_name=app_config.CLOUDINARY_RELAY_CLOUD_NAME,
        env_cloudinary_api_key=app_config.CLOUDINARY_RELAY_API_KEY,
        env_cloudinary_api_secret=app_config.CLOUDINARY_RELAY_API_SECRET,
        env_cloudinary_folder=app_config.CLOUDINARY_RELAY_FOLDER,
    )

    def merge_field(value: str | None, saved: str, *, secret: bool = False) -> str:
        if value is None:
            return saved
        normalized = value.strip()
        if secret and not normalized:
            return saved
        return normalized

    endpoint = merge_field(body.endpoint, current.endpoint)
    bucket = merge_field(body.bucket, current.bucket)
    access_key_id = merge_field(body.access_key_id, current.access_key_id, secret=True)
    access_key_secret = merge_field(
        body.access_key_secret, current.access_key_secret, secret=True
    )
    cloud_name = merge_field(body.cloud_name, current.cloud_name)
    cloudinary_api_key = merge_field(
        body.cloudinary_api_key, current.cloudinary_api_key, secret=True
    )
    cloudinary_api_secret = merge_field(
        body.cloudinary_api_secret, current.cloudinary_api_secret, secret=True
    )
    cloudinary_folder = merge_field(
        body.cloudinary_folder, current.cloudinary_folder
    ).strip("/")
    if provider == "cloudinary":
        required = {
            "cloudName": cloud_name,
            "apiKey": cloudinary_api_key,
            "apiSecret": cloudinary_api_secret,
        }
    else:
        required = {
            "endpoint": endpoint,
            "bucket": bucket,
            "accessKeyId": access_key_id,
            "accessKeySecret": access_key_secret,
        }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise HTTPException(
            status_code=400, detail=f"missing fields: {', '.join(missing)}"
        )
    save_media_relay_config(
        provider=provider,
        ttl_seconds=body.ttl_seconds,
        endpoint=endpoint,
        bucket=bucket,
        access_key_id=access_key_id,
        access_key_secret=access_key_secret,
        cloud_name=cloud_name,
        cloudinary_api_key=cloudinary_api_key,
        cloudinary_api_secret=cloudinary_api_secret,
        cloudinary_folder=cloudinary_folder,
    )
    return {"ok": True, "data": _media_relay_status()}


@router.post("/custom/newapi/init")
async def init_custom_newapi(body: NewApiInitBody = NewApiInitBody()) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        setup_status = ensure_newapi_setup(cfg, _setup_credentials_from_request(body))
        admin = ensure_admin_access_token(cfg)
        token_name = (
            body.token_name or cfg.relay_token_name
        ).strip() or cfg.relay_token_name
        token = create_or_reuse_relay_token(
            cfg,
            admin,
            name=token_name,
            group=body.group,
            unlimited_quota=body.unlimited_quota,
            remain_quota=body.remain_quota,
            expired_time=body.expired_time,
            reuse_existing=body.reuse_existing,
        )
        relay_base_url = normalize_relay_base_url(cfg.admin_base_url)
        save_custom_newapi_gateway(
            base_url=relay_base_url,
            api_key=token["key"],
            admin_base_url=cfg.admin_base_url,
            token_name=str(token["name"]),
            token_id=token["tokenId"],
            activate=True,
        )
        _save_request_database_config(cfg, body.database)
        runtime = refresh_model_gateway_runtime()
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "ok": True,
        "data": {
            "mode": "custom",
            "newApiAdminBaseUrl": cfg.admin_base_url,
            "newApiBaseUrl": relay_base_url,
            "adminUserId": admin.admin_user_id,
            "adminUsername": admin.admin_username,
            "adminTokenCreated": admin.token_created,
            "adminTokenPreview": mask_token(admin.access_token),
            "newApiSetup": {
                "initialized": setup_status.initialized,
                "rootInitialized": setup_status.root_initialized,
                "databaseType": setup_status.database_type,
                "setupPerformed": setup_status.setup_performed,
                "alreadyInitialized": setup_status.already_initialized,
            },
            "relayToken": {
                "created": bool(token["created"]),
                "tokenId": token["tokenId"],
                "name": token["name"],
                "keyPreview": token["keyPreview"],
            },
            "database": build_provisioner_status()["database"],
            "effective": build_model_gateway_status(
                official_base_url=app_config.OFFICIAL_NEWAPI_BASE_URL,
                official_api_key=app_config.NEWAPI_API_KEY,
            )["effective"],
            "runtime": runtime,
        },
    }


@router.post("/custom/newapi/provider-channels")
async def save_custom_newapi_provider_channels(
    body: SaveProviderChannelsBody,
) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        saved = save_newapi_provider_channels(
            [
                {
                    "provider": channel.provider,
                    "upstreamKey": channel.upstream_key or "",
                    "baseUrl": channel.base_url or "",
                }
                for channel in body.channels
            ]
        )
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "ok": True,
        "data": {
            "channels": [
                {
                    "provider": channel["provider"],
                    "configured": bool(channel["upstreamKey"]),
                    "upstreamKeyPreview": mask_token(channel["upstreamKey"]),
                    "baseUrl": channel["baseUrl"],
                }
                for channel in saved
            ]
        },
    }


@router.post("/custom/newapi/provider-channel/sync")
async def sync_custom_newapi_provider_channel(
    body: SyncProviderChannelBody,
) -> dict[str, Any]:
    provider = str(body.provider or "").strip().lower()
    if not provider:
        raise HTTPException(status_code=400, detail="provider is required")
    try:
        require_ce_gateway_management()
        saved_channel = get_newapi_provider_channel(provider) or {}
        upstream_key = (body.upstream_key or "").strip() or saved_channel.get(
            "upstreamKey", ""
        )
        if not upstream_key:
            raise ValueError(f"upstreamKey is required for provider {provider}")
        base_url = (
            body.base_url
            if body.base_url is not None
            else saved_channel.get("baseUrl", "")
        )
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        admin = ensure_admin_access_token(cfg)
        result = update_provider_channel_credentials(
            cfg,
            admin,
            provider=provider,
            upstream_key=upstream_key,
            base_url=base_url,
        )
        saved = []
        if result.get("ok"):
            saved = save_newapi_provider_channels(
                [
                    {
                        "provider": provider,
                        "upstreamKey": upstream_key,
                        "baseUrl": base_url or "",
                    }
                ]
            )
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sent_payload = result.get("sentPayload")
    return {
        "ok": result["ok"],
        "data": {
            "provider": provider,
            "channelId": result.get("channelId"),
            "httpStatus": result.get("httpStatus"),
            "newApiResponse": result.get("newApiResponse"),
            "sentPayload": (
                _mask_sent_channel_payload(sent_payload)
                if isinstance(sent_payload, dict) and "channel" in sent_payload
                else sent_payload
            ),
            "savedChannel": next(
                (
                    {
                        "provider": channel["provider"],
                        "configured": bool(channel["upstreamKey"]),
                        "upstreamKeyPreview": mask_token(channel["upstreamKey"]),
                        "baseUrl": channel["baseUrl"],
                    }
                    for channel in saved
                    if channel["provider"] == provider
                ),
                None,
            ),
        },
    }


@router.post("/custom/newapi/channels")
async def create_custom_newapi_channel(body: CreateChannelBody) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        admin = ensure_admin_access_token(cfg)
        payload = _build_channel_payload_from_spec(body)
        result = upsert_channel(cfg, admin, payload)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "ok": result["ok"],
        "data": {
            "newApiAdminBaseUrl": cfg.admin_base_url,
            "httpStatus": result["httpStatus"],
            "newApiResponse": result["newApiResponse"],
            "action": result.get("action"),
            "channelId": result.get("channelId"),
            "sentPayload": _mask_sent_channel_payload(
                result.get("sentPayload") or payload
            ),
        },
    }


@router.post("/custom/newapi/channels/batch")
async def create_custom_newapi_channels_batch(
    body: CreateChannelsBatchBody,
) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        admin = ensure_admin_access_token(cfg)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    results: list[dict[str, Any]] = []
    for index, channel in enumerate(body.channels):
        try:
            payload = _build_channel_payload_from_spec(channel)
            result = upsert_channel(cfg, admin, payload)
            item: dict[str, Any] = {
                "index": index,
                "ok": result["ok"],
                "httpStatus": result["httpStatus"],
                "newApiResponse": result["newApiResponse"],
                "action": result.get("action"),
                "channelId": result.get("channelId"),
                "sentPayload": _mask_sent_channel_payload(
                    result.get("sentPayload") or payload
                ),
            }
            if not result["ok"]:
                item["error"] = "NewAPI rejected channel creation"
            results.append(item)
        except Exception as exc:
            results.append(
                {
                    "index": index,
                    "ok": False,
                    "error": str(exc),
                }
            )

    succeeded = sum(1 for item in results if item["ok"])
    failed = len(results) - succeeded
    return {
        "ok": failed == 0,
        "data": {
            "newApiAdminBaseUrl": cfg.admin_base_url,
            "total": len(results),
            "succeeded": succeeded,
            "failed": failed,
            "results": results,
        },
    }


@router.post("/custom/newapi/embedding-model")
async def save_custom_newapi_embedding_model(
    body: SaveEmbeddingModelBody,
) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        spec, normalized_model = _build_embedding_model_channel_spec(body)
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        admin = ensure_admin_access_token(cfg)
        payload = _build_channel_payload_from_spec(spec)
        result = upsert_channel(cfg, admin, payload)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    item: dict[str, Any] = {
        "provider": spec.provider,
        "ok": result["ok"],
        "httpStatus": result["httpStatus"],
        "newApiResponse": result["newApiResponse"],
        "action": result.get("action"),
        "channelId": result.get("channelId"),
        "sentPayload": _mask_sent_channel_payload(result.get("sentPayload") or payload),
    }
    if not result["ok"]:
        response = result.get("newApiResponse")
        message = ""
        if isinstance(response, dict):
            message = str(
                response.get("message") or response.get("error") or ""
            ).strip()
        item["error"] = message or "NewAPI rejected embedding model channel update"
        return {
            "ok": False,
            "data": {
                "newApiAdminBaseUrl": cfg.admin_base_url,
                "embeddingModel": {},
                "result": item,
            },
        }

    saved = save_newapi_embedding_model_config(
        provider=normalized_model["provider"],
        upstream_model=normalized_model["upstreamModel"],
        dimension=normalized_model["dimension"],
        batch_size=normalized_model.get("batchSize"),
        send_dimensions=normalized_model["sendDimensions"],
    )
    return {
        "ok": True,
        "data": {
            "newApiAdminBaseUrl": cfg.admin_base_url,
            "embeddingModel": saved,
            "result": item,
        },
    }


@router.post("/custom/newapi/media-models")
async def save_custom_newapi_media_models(body: SaveMediaModelsBody) -> dict[str, Any]:
    try:
        require_ce_gateway_management()
        specs, normalized_models = _build_media_model_channel_specs(body.models)
        cfg = _get_provisioner_config_from_request(body.new_api_base_url, body.database)
        admin = ensure_admin_access_token(cfg)
    except PermissionError as exc:
        raise _permission_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    results: list[dict[str, Any]] = []
    for index, channel in enumerate(specs):
        try:
            payload = _build_channel_payload_from_spec(channel)
            result = upsert_channel(cfg, admin, payload)
            item: dict[str, Any] = {
                "index": index,
                "provider": channel.provider,
                "ok": result["ok"],
                "httpStatus": result["httpStatus"],
                "newApiResponse": result["newApiResponse"],
                "action": result.get("action"),
                "channelId": result.get("channelId"),
                "sentPayload": _mask_sent_channel_payload(
                    result.get("sentPayload") or payload
                ),
            }
            if not result["ok"]:
                response = result.get("newApiResponse")
                message = ""
                if isinstance(response, dict):
                    message = str(
                        response.get("message") or response.get("error") or ""
                    ).strip()
                item["error"] = message or "NewAPI rejected media model channel update"
            results.append(item)
        except Exception as exc:
            results.append(
                {
                    "index": index,
                    "provider": channel.provider,
                    "ok": False,
                    "error": str(exc),
                }
            )

    succeeded = sum(1 for item in results if item["ok"])
    failed = len(results) - succeeded
    if failed == 0:
        save_newapi_media_model_mappings(normalized_models)

    return {
        "ok": failed == 0,
        "data": {
            "newApiAdminBaseUrl": cfg.admin_base_url,
            "total": len(results),
            "succeeded": succeeded,
            "failed": failed,
            "models": normalized_models if failed == 0 else {},
            "results": results,
        },
    }

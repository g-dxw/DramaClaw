from __future__ import annotations

import sqlite3

import pytest
import respx
from httpx import Response

from novelvideo import config
from novelvideo.ports.auth_contract import AuthError, AuthFailureReason
from novelvideo.ports.local.auth import FileAuthPort, current_niffler_api_key


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(config, "STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("NIFFLER_AUTH_BASE_URL", "http://niffler.test")
    monkeypatch.setenv("DRAMACLAW_AUTH_REQUIRED", "1")
    monkeypatch.delenv("DRAMACLAW_AUTH_SECRET", raising=False)


@pytest.mark.asyncio
@respx.mock
async def test_login_proxies_niffler_and_creates_dramaclaw_key(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    login = respx.post("http://niffler.test/api/auth/login").mock(
        return_value=Response(200, json={"access_token": "n-token", "user_id": "n-1", "username": "alice"})
    )
    me = respx.get("http://niffler.test/api/auth/me").mock(
        return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"})
    )
    keys = respx.get("http://niffler.test/api/users/me/api-keys").mock(
        return_value=Response(200, json={"data": [{"id": "key-1", "name": "test", "status": "active"}]})
    )
    detail = respx.get("http://niffler.test/api/users/me/api-keys/key-1?include_key=true").mock(
        return_value=Response(200, json={"id": "key-1", "key": "sk-alice"})
    )

    port = FileAuthPort()
    session, user = await port.login("alice", "password")

    assert login.called and me.called and keys.called and detail.called
    assert user == {
        "id": "n-1",
        "user_id": "n-1",
        "username": "alice",
        "role": "user",
        "niffler_user_id": "n-1",
    }
    await port.verify_session(session)
    assert current_niffler_api_key() == "sk-alice"

    reloaded = FileAuthPort()
    respx.get("http://niffler.test/api/auth/me").mock(return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"}))
    public = await reloaded.verify_session(session)
    assert public == user
    assert current_niffler_api_key() == "sk-alice"
    assert "niffler_api_key" not in public


@pytest.mark.asyncio
@respx.mock
async def test_login_reuses_existing_dramaclaw_key(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    respx.post("http://niffler.test/api/auth/login").mock(
        return_value=Response(200, json={"access_token": "n-token", "user_id": "n-1", "username": "alice"})
    )
    respx.get("http://niffler.test/api/auth/me").mock(
        return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"})
    )
    respx.get("http://niffler.test/api/users/me/api-keys").mock(
        return_value=Response(200, json={"data": [{"id": "key-1", "name": "DramaClaw", "feature_settings": {"dramaclaw": True}}]})
    )
    detail = respx.get("http://niffler.test/api/users/me/api-keys/key-1").mock(
        return_value=Response(200, json={"id": "key-1", "key": "sk-existing"})
    )
    create = respx.post("http://niffler.test/api/users/me/api-keys").mock(return_value=Response(500))

    port = FileAuthPort()
    session, user = await port.login("alice", "password")

    assert user["niffler_user_id"] == "n-1"
    assert detail.called
    assert not create.called
    await port.verify_session(session)
    assert current_niffler_api_key() == "sk-existing"


@pytest.mark.asyncio
@respx.mock
async def test_login_prefers_dramaclaw_key_over_another_active_key(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    respx.post("http://niffler.test/api/auth/login").mock(
        return_value=Response(200, json={"access_token": "n-token", "user_id": "n-1", "username": "alice"})
    )
    respx.get("http://niffler.test/api/auth/me").mock(
        return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"})
    )
    respx.get("http://niffler.test/api/users/me/api-keys").mock(
        return_value=Response(
            200,
            json={
                "data": [
                    {"id": "chat-key", "name": "Chat", "status": "active"},
                    {
                        "id": "dramaclaw-key",
                        "name": "DramaClaw",
                        "status": "active",
                        "feature_settings": {"dramaclaw": True},
                    },
                ]
            },
        )
    )
    chat_detail = respx.get("http://niffler.test/api/users/me/api-keys/chat-key").mock(
        return_value=Response(200, json={"id": "chat-key", "key": "sk-chat"})
    )
    dramaclaw_detail = respx.get("http://niffler.test/api/users/me/api-keys/dramaclaw-key").mock(
        return_value=Response(200, json={"id": "dramaclaw-key", "key": "sk-dramaclaw"})
    )

    session, _ = await FileAuthPort().login("alice", "password")

    assert session.startswith("niffler-")
    assert dramaclaw_detail.called
    assert not chat_detail.called


@pytest.mark.asyncio
@respx.mock
async def test_available_models_use_niffler_user_session(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    available = respx.get(
        "http://niffler.test/api/users/me/available-models",
        params={"skip": 0, "limit": 1000},
    ).mock(
        return_value=Response(
            200,
            json={
                "models": [
                    {
                        "id": "model-record-1",
                        "name": "image-real",
                        "supported_capabilities": ["image_generation"],
                    }
                ],
                "total": 1,
            },
        )
    )
    port = FileAuthPort()
    port._sessions["session-1"] = {
        "id": "n-1",
        "niffler_user_id": "n-1",
        "niffler_session": "n-token",
        "niffler_device_id": "device-1",
    }

    models = await port.list_niffler_available_models("session-1", "n-1")

    assert models[0]["name"] == "image-real"
    assert available.calls[0].request.headers["authorization"] == "Bearer n-token"
    assert available.calls[0].request.headers["x-client-device-id"] == "device-1"


@pytest.mark.asyncio
@respx.mock
async def test_invalid_niffler_login_raises_invalid(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    respx.post("http://niffler.test/api/auth/login").mock(return_value=Response(401, json={"detail": "invalid credentials"}))

    with pytest.raises(AuthError) as exc:
        await FileAuthPort().login("alice", "wrong")

    assert exc.value.reason == AuthFailureReason.INVALID


@pytest.mark.asyncio
@respx.mock
async def test_revoked_binding_invalidates_persisted_session(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    respx.post("http://niffler.test/api/auth/login").mock(return_value=Response(200, json={"access_token": "n-token", "user_id": "n-1", "username": "alice"}))
    respx.get("http://niffler.test/api/auth/me").mock(return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"}))
    respx.get("http://niffler.test/api/users/me/api-keys").mock(return_value=Response(200, json={"data": [{"id": "key-1", "status": "active"}]}))
    respx.get("http://niffler.test/api/users/me/api-keys/key-1?include_key=true").mock(return_value=Response(200, json={"id": "key-1", "key": "sk-alice"}))
    port = FileAuthPort()
    session, _ = await port.login("alice", "password")
    with sqlite3.connect(port._db_path) as db:
        db.execute("UPDATE dramaclaw_niffler_bindings SET status = 'revoked' WHERE niffler_user_id = 'n-1'")
        db.commit()

    respx.get("http://niffler.test/api/auth/me").mock(return_value=Response(200, json={"id": "n-1", "username": "alice", "role": "user"}))

    with pytest.raises(AuthError) as exc:
        await FileAuthPort().verify_session(session)
    assert exc.value.reason in {AuthFailureReason.INVALID, AuthFailureReason.REVOKED}

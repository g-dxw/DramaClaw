"""Local CE authentication port implementations."""

from __future__ import annotations

import os
import time
import sqlite3
import contextvars
from pathlib import Path
from dataclasses import replace
import httpx
import logging
from cryptography.fernet import Fernet

from ulid import ULID

from novelvideo.ports.auth_contract import (
    AgentAuthenticatedUser,
    AgentSessionToken,
    AuthenticatedUser,
    AuthError,
    AuthFailureReason,
)

_CURRENT_NIFFLER_KEY: contextvars.ContextVar[str] = contextvars.ContextVar("current_niffler_key", default="")
_CURRENT_NIFFLER_USER_ID: contextvars.ContextVar[str] = contextvars.ContextVar("current_niffler_user_id", default="")
logger = logging.getLogger("novelvideo.auth.niffler")
DRAMACLAW_KEY_NAME = "DramaClaw"
DRAMACLAW_KEY_MARKER = "dramaclaw"


def current_niffler_api_key() -> str:
    return _CURRENT_NIFFLER_KEY.get()


def current_niffler_user_id() -> str:
    return _CURRENT_NIFFLER_USER_ID.get()


def _mask_api_key(value: str) -> str:
    clean = str(value or "").strip()
    if len(clean) <= 10:
        return "*" * len(clean)
    return f"{clean[:4]}...{clean[-4:]}"


def activate_niffler_user(user_id: str) -> None:
    """Load a user's encrypted Niffler key into the current task context."""
    if not user_id:
        _CURRENT_NIFFLER_KEY.set("")
        _CURRENT_NIFFLER_USER_ID.set("")
        return
    _CURRENT_NIFFLER_USER_ID.set(str(user_id).strip())
    from novelvideo import config
    path = Path(config.STATE_DIR) / "local" / "settings.db"
    try:
        with sqlite3.connect(path) as db:
            row = db.execute("SELECT api_key_ciphertext, status FROM dramaclaw_niffler_bindings WHERE niffler_user_id = ?", (user_id,)).fetchone()
        if not row or row[1] != "active":
            _CURRENT_NIFFLER_KEY.set("")
            return
        _CURRENT_NIFFLER_KEY.set(Fernet(_fernet_key_for_path(path)).decrypt(str(row[0]).encode()).decode())
    except Exception:
        _CURRENT_NIFFLER_KEY.set("")


def _fernet_key_for_path(path: Path) -> bytes:
    raw = os.environ.get("DRAMACLAW_AUTH_SECRET", "").strip()
    if raw:
        return raw.encode()
    import base64
    return base64.urlsafe_b64encode(__import__("hashlib").sha256(str(path).encode()).digest())


class FileAuthPort:
    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}
        self._db_path = self._settings_path()
        self._init_db()

    def _settings_path(self) -> Path:
        from novelvideo import config
        return Path(config.STATE_DIR) / "local" / "settings.db"

    def _init_db(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self._db_path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS dramaclaw_niffler_bindings (niffler_user_id TEXT PRIMARY KEY, username TEXT NOT NULL, api_key_id TEXT NOT NULL, api_key_ciphertext TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active', updated_at REAL NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS dramaclaw_sessions (session_id TEXT PRIMARY KEY, user_json TEXT NOT NULL, niffler_session_ciphertext TEXT, updated_at REAL NOT NULL)")
            columns = {str(row[1]) for row in db.execute("PRAGMA table_info(dramaclaw_sessions)").fetchall()}
            if "niffler_session_ciphertext" not in columns:
                db.execute("ALTER TABLE dramaclaw_sessions ADD COLUMN niffler_session_ciphertext TEXT")
            db.commit()

    def _fernet(self) -> Fernet:
        raw = os.environ.get("DRAMACLAW_AUTH_SECRET", "").strip()
        if not raw:
            raw = _fernet_key_for_path(self._db_path)
        try:
            return Fernet(raw.encode() if isinstance(raw, str) else raw)
        except Exception as exc:
            raise RuntimeError("DRAMACLAW_AUTH_SECRET must be a valid Fernet key") from exc

    def _niffler_base(self) -> str:
        base = (os.environ.get("NIFFLER_AUTH_BASE_URL", "").strip() or os.environ.get("NIFFLER_PUBLIC_URL", "").strip() or "http://127.0.0.1:8084").rstrip("/")
        while base.endswith("/v1"):
            base = base[:-3].rstrip("/")
        return base

    async def login(self, username: str, password: str) -> tuple[str, dict]:
        base = self._niffler_base()
        device_id = f"dramaclaw-{ULID()}"
        try:
            async with httpx.AsyncClient(base_url=base, timeout=20.0, follow_redirects=True) as client:
                response = await client.post("/api/auth/login", headers={"x-client-device-id": device_id}, json={"username": username, "email": username, "password": password, "auth_type": "local"})
                if response.status_code in {401, 403}:
                    raise AuthError(AuthFailureReason.INVALID, "Niffler login failed")
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
                    payload = {**payload, **payload["data"]}
                token = str(payload.get("access_token") or payload.get("token") or "").strip()
                cookies = response.cookies
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                me = await client.get("/api/auth/me", headers={**headers, "x-client-device-id": device_id}, cookies=cookies)
                if me.status_code in {401, 403}:
                    raise AuthError(AuthFailureReason.INVALID, "Niffler session is invalid")
                me.raise_for_status()
                user = me.json()
                if isinstance(user, dict) and isinstance(user.get("data"), dict):
                    user = {**user, **user["data"]}
                niffler_user_id = str(user.get("id") or user.get("user_id") or payload.get("user_id") or "").strip()
                niffler_username = str(user.get("username") or payload.get("username") or username).strip()
                if not niffler_user_id:
                    raise AuthError(AuthFailureReason.INVALID, "Niffler did not return a user id")
                key_id, api_key = await self._ensure_key(client, {**headers, "x-client-device-id": device_id}, cookies, niffler_user_id)
        except AuthError:
            raise
        except httpx.HTTPStatusError as exc:
            logger.warning("Niffler auth stage failed status=%s path=%s", exc.response.status_code, exc.request.url.path)
            if exc.response.status_code in {401, 403}:
                raise AuthError(AuthFailureReason.INVALID, "Niffler login failed") from exc
            raise RuntimeError(f"Niffler authentication request failed ({exc.response.status_code})") from exc
        except httpx.HTTPError as exc:
            logger.warning("Niffler auth transport failed type=%s", type(exc).__name__)
            raise RuntimeError("Niffler authentication service unavailable") from exc
        session = f"niffler-{ULID()}"
        record = {"id": niffler_user_id, "user_id": niffler_user_id, "username": niffler_username, "role": str(user.get("role") or "user"), "niffler_user_id": niffler_user_id, "niffler_session": token, "niffler_device_id": device_id, "niffler_api_key_id": key_id, "niffler_api_key": api_key}
        self._sessions[session] = record
        encrypted = self._fernet().encrypt(api_key.encode()).decode()
        with sqlite3.connect(self._db_path) as db:
            db.execute("INSERT INTO dramaclaw_niffler_bindings(niffler_user_id, username, api_key_id, api_key_ciphertext, status, updated_at) VALUES (?, ?, ?, ?, 'active', ?) ON CONFLICT(niffler_user_id) DO UPDATE SET username=excluded.username, api_key_id=excluded.api_key_id, api_key_ciphertext=excluded.api_key_ciphertext, status='active', updated_at=excluded.updated_at", (niffler_user_id, niffler_username, key_id, encrypted, time.time()))
            persisted = {**self._public_user(record), "niffler_device_id": device_id}
            session_ciphertext = self._fernet().encrypt(token.encode()).decode() if token else ""
            db.execute("INSERT OR REPLACE INTO dramaclaw_sessions(session_id, user_json, niffler_session_ciphertext, updated_at) VALUES (?, ?, ?, ?)", (session, __import__('json').dumps(persisted), session_ciphertext, time.time()))
            db.commit()
        self._migrate_legacy_projects(niffler_user_id, niffler_username)
        return session, self._public_user(self._sessions[session])

    def _migrate_legacy_projects(self, user_id: str, username: str) -> None:
        """Bind pre-auth CE projects to the first authenticated Niffler user."""
        projects_path = self._db_path.with_name("projects.db")
        if not projects_path.exists():
            return
        try:
            with sqlite3.connect(projects_path) as db:
                db.execute("UPDATE projects SET owner_type='user', owner_id=?, owner_username=? WHERE owner_id='local'", (user_id, username))
                db.commit()
        except sqlite3.Error:
            # Authentication must remain usable if an old/partial projects DB
            # has not been initialized yet.
            return

    async def _ensure_key(self, client, headers, cookies, user_id: str) -> tuple[str, str]:
        auth = {**headers}
        rows = await client.get("/api/users/me/api-keys", headers=auth, cookies=cookies)
        logger.info("Niffler key list status=%s user=%s", rows.status_code, user_id)
        rows.raise_for_status()
        data = rows.json()
        if isinstance(data, dict) and isinstance(data.get("data"), dict):
            data = data["data"]
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("data") or data.get("api_keys") or data.get("keys") or data.get("items") or []
            if isinstance(items, dict):
                items = items.get("data") or items.get("api_keys") or items.get("keys") or items.get("items") or []
        else:
            items = []
        active_items = [
            item
            for item in items
            if isinstance(item, dict)
            and str(item.get("status") or ("active" if item.get("is_active", True) else "disabled"))
            .strip()
            .lower()
            == "active"
            and str(item.get("id") or "").strip()
        ]
        preferred_key_id = ""
        try:
            with sqlite3.connect(self._db_path) as db:
                row = db.execute(
                    "SELECT api_key_id FROM dramaclaw_niffler_bindings "
                    "WHERE niffler_user_id = ? AND status = 'active'",
                    (user_id,),
                ).fetchone()
            preferred_key_id = str(row[0] or "").strip() if row else ""
        except sqlite3.Error:
            preferred_key_id = ""

        def is_dramaclaw_key(item: dict) -> bool:
            feature_settings = item.get("feature_settings")
            if isinstance(feature_settings, dict) and feature_settings.get("dramaclaw") is True:
                return True
            return str(item.get("name") or "").strip().lower() == "dramaclaw"

        active_items.sort(
            key=lambda item: (
                0 if str(item.get("id")) == preferred_key_id else 1 if is_dramaclaw_key(item) else 2
            )
        )
        for item in active_items:
            key_id = str(item.get("id") or "")
            detail = await client.get(f"/api/users/me/api-keys/{key_id}?include_key=true", headers=auth, cookies=cookies)
            logger.info("Niffler key detail status=%s user=%s key_id=%s", detail.status_code, user_id, key_id)
            detail.raise_for_status()
            detail_data = detail.json()
            if isinstance(detail_data, dict) and isinstance(detail_data.get("data"), dict):
                detail_data = detail_data["data"]
            key = detail_data.get("key") or detail_data.get("api_key")
            if key:
                # Keep the user's explicit selection across login. Otherwise
                # prefer the DramaClaw-marked key before falling back to the
                # first active key. Login must not create an account key.
                return key_id, str(key)
        raise RuntimeError("Niffler account has no active API key")

    def _session_record(self, raw_cookie: str) -> dict:
        record = self._sessions.get(raw_cookie)
        if record is not None:
            return record
        with sqlite3.connect(self._db_path) as db:
            row = db.execute("SELECT user_json, niffler_session_ciphertext FROM dramaclaw_sessions WHERE session_id = ?", (raw_cookie,)).fetchone()
        if not row:
            raise AuthError(AuthFailureReason.MISSING, "Niffler session required")
        record = __import__('json').loads(row[0])
        if not row[1]:
            raise AuthError(AuthFailureReason.INVALID, "Niffler session is unavailable")
        try:
            record["niffler_session"] = self._fernet().decrypt(str(row[1]).encode()).decode()
        except Exception as exc:
            raise AuthError(AuthFailureReason.INVALID, "Niffler session is invalid") from exc
        self._sessions[raw_cookie] = record
        return record

    def _session_headers(self, record: dict) -> dict[str, str]:
        token = str(record.get("niffler_session") or "").strip()
        device = str(record.get("niffler_device_id") or "").strip()
        if not token or not device:
            raise AuthError(AuthFailureReason.INVALID, "Niffler session is unavailable")
        return {"Authorization": f"Bearer {token}", "x-client-device-id": device}

    async def list_niffler_api_keys(self, raw_cookie: str, user_id: str) -> list[dict]:
        record = self._session_record(raw_cookie)
        if str(record.get("niffler_user_id") or record.get("id")) != str(user_id):
            raise AuthError(AuthFailureReason.INVALID, "Niffler session user mismatch")
        async with httpx.AsyncClient(base_url=self._niffler_base(), timeout=15.0, trust_env=False) as client:
            response = await client.get("/api/users/me/api-keys", headers=self._session_headers(record))
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
            payload = payload["data"]
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = payload.get("data") or payload.get("api_keys") or payload.get("keys") or payload.get("items") or []
        else:
            items = []
        if isinstance(items, dict):
            items = items.get("data") or items.get("api_keys") or items.get("keys") or items.get("items") or []
        with sqlite3.connect(self._db_path) as db:
            selected = db.execute("SELECT api_key_id FROM dramaclaw_niffler_bindings WHERE niffler_user_id = ? AND status = 'active'", (user_id,)).fetchone()
        selected_id = str(selected[0]) if selected else ""
        result = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            key_id = str(item["id"])
            status = str(item.get("status") or ("active" if item.get("is_active", True) else "disabled")).strip().lower()
            if status != "active":
                continue
            key_preview = str(item.get("key_display") or item.get("keyDisplay") or item.get("key_preview") or item.get("keyPreview") or item.get("masked_key") or "").strip()
            result.append({"id": key_id, "name": str(item.get("name") or key_id), "status": str(item.get("status") or ("active" if item.get("is_active", True) else "disabled")), "createdAt": item.get("created_at") or item.get("createdAt"), "expiresAt": item.get("expires_at") or item.get("expiresAt"), "keyPreview": key_preview, "selected": key_id == selected_id})
        return result

    async def list_niffler_available_models(
        self, raw_cookie: str, user_id: str
    ) -> list[dict]:
        record = self._session_record(raw_cookie)
        if str(record.get("niffler_user_id") or record.get("id")) != str(user_id):
            raise AuthError(AuthFailureReason.INVALID, "Niffler session user mismatch")

        limit = 1000
        skip = 0
        result: list[dict] = []
        async with httpx.AsyncClient(
            base_url=self._niffler_base(), timeout=15.0, trust_env=False
        ) as client:
            while True:
                response = await client.get(
                    "/api/users/me/available-models",
                    params={"skip": skip, "limit": limit},
                    headers=self._session_headers(record),
                )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
                    payload = payload["data"]
                if not isinstance(payload, dict):
                    raise RuntimeError("Niffler returned an invalid available-models response")
                items = payload.get("models") or payload.get("items") or []
                if not isinstance(items, list):
                    raise RuntimeError("Niffler returned an invalid available-models list")
                page = [item for item in items if isinstance(item, dict)]
                result.extend(page)
                total = payload.get("total")
                if not page or len(page) < limit:
                    break
                if isinstance(total, int) and len(result) >= total:
                    break
                skip += len(page)
        return result

    async def select_niffler_api_key(self, raw_cookie: str, user_id: str, key_id: str) -> dict:
        record = self._session_record(raw_cookie)
        if str(record.get("niffler_user_id") or record.get("id")) != str(user_id):
            raise AuthError(AuthFailureReason.INVALID, "Niffler session user mismatch")
        async with httpx.AsyncClient(base_url=self._niffler_base(), timeout=15.0, trust_env=False) as client:
            response = await client.get(f"/api/users/me/api-keys/{key_id}?include_key=true", headers=self._session_headers(record))
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
            payload = payload["data"]
        if not isinstance(payload, dict):
            raise RuntimeError("Niffler returned an invalid API key detail")
        selected_key = str(payload.get("key") or payload.get("api_key") or "").strip()
        if not selected_key:
            raise RuntimeError("Niffler did not return the selected API key")
        with sqlite3.connect(self._db_path) as db:
            encrypted = self._fernet().encrypt(selected_key.encode()).decode()
            db.execute(
                "UPDATE dramaclaw_niffler_bindings "
                "SET api_key_id = ?, api_key_ciphertext = ?, updated_at = ? "
                "WHERE niffler_user_id = ?",
                (str(key_id), encrypted, time.time(), user_id),
            )
            db.commit()
        _CURRENT_NIFFLER_KEY.set(selected_key)
        _CURRENT_NIFFLER_USER_ID.set(str(user_id))
        return {"id": str(key_id), "keyPreview": _mask_api_key(selected_key)}

    def _public_user(self, user: dict) -> dict:
        return {k: user[k] for k in ("id", "user_id", "username", "role", "niffler_user_id") if k in user}

    async def verify_session(self, raw_cookie: str | None) -> dict:
        if raw_cookie:
            record = self._sessions.get(raw_cookie)
            if record is None:
                with sqlite3.connect(self._db_path) as db:
                    row = db.execute("SELECT user_json, niffler_session_ciphertext FROM dramaclaw_sessions WHERE session_id = ?", (raw_cookie,)).fetchone()
                if row:
                    record = __import__('json').loads(row[0])
                    if row[1]:
                        try:
                            record["niffler_session"] = self._fernet().decrypt(str(row[1]).encode()).decode()
                        except Exception as exc:
                            raise AuthError(AuthFailureReason.INVALID, "DramaClaw session is invalid") from exc
                    with sqlite3.connect(self._db_path) as db:
                        binding = db.execute("SELECT api_key_ciphertext, api_key_id, status FROM dramaclaw_niffler_bindings WHERE niffler_user_id = ?", (record.get("niffler_user_id") or record.get("id"),)).fetchone()
                    if binding and binding[2] == "active":
                        try:
                            record["niffler_api_key"] = self._fernet().decrypt(str(binding[0]).encode()).decode()
                            record["niffler_api_key_id"] = str(binding[1])
                        except Exception:
                            raise AuthError(AuthFailureReason.REVOKED, "DramaClaw Niffler binding is invalid")
                    self._sessions[raw_cookie] = record
            if record:
                # Binding status is authoritative even when the session is
                # already cached in memory; revocation must take effect on
                # the next protected request.
                niffler_user_id = str(record.get("niffler_user_id") or record.get("id") or "")
                with sqlite3.connect(self._db_path) as db:
                    binding = db.execute(
                        "SELECT api_key_ciphertext, api_key_id, status FROM dramaclaw_niffler_bindings WHERE niffler_user_id = ?",
                        (niffler_user_id,),
                    ).fetchone()
                if not binding or binding[2] != "active":
                    _CURRENT_NIFFLER_KEY.set("")
                    raise AuthError(AuthFailureReason.REVOKED, "DramaClaw Niffler binding is inactive")
                try:
                    record["niffler_api_key"] = self._fernet().decrypt(str(binding[0]).encode()).decode()
                    record["niffler_api_key_id"] = str(binding[1])
                except Exception as exc:
                    _CURRENT_NIFFLER_KEY.set("")
                    raise AuthError(AuthFailureReason.INVALID, "DramaClaw Niffler binding is invalid") from exc
                await self._validate_niffler_session(record)
                if not str(record.get("niffler_api_key") or "").strip():
                    raise AuthError(AuthFailureReason.REVOKED, "Please rebind DramaClaw")
                _CURRENT_NIFFLER_KEY.set(str(record.get("niffler_api_key") or ""))
                _CURRENT_NIFFLER_USER_ID.set(niffler_user_id)
                return self._public_user(record)
        if os.environ.get("DRAMACLAW_AUTH_REQUIRED", "0").strip().lower() in {"1", "true", "yes", "on"}:
            raise AuthError(AuthFailureReason.MISSING if not raw_cookie else AuthFailureReason.INVALID, "Niffler session required")
        username = os.environ.get("ST_LOCAL_USERNAME", "").strip() or "local"
        _CURRENT_NIFFLER_KEY.set("")
        _CURRENT_NIFFLER_USER_ID.set("local")
        return AuthenticatedUser(id="local", username=username, role="owner").to_legacy_dict()

    async def _validate_niffler_session(self, record: dict) -> None:
        token = str(record.get("niffler_session") or "").strip()
        if not token:
            raise AuthError(AuthFailureReason.INVALID, "Niffler session is unavailable")
        try:
            device_id = str(record.get("niffler_device_id") or "").strip()
            if not device_id:
                raise AuthError(AuthFailureReason.INVALID, "Niffler session device is unavailable")
            async with httpx.AsyncClient(base_url=self._niffler_base(), timeout=10.0) as client:
                response = await client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}", "x-client-device-id": device_id})
            if response.status_code == 403:
                raise AuthError(AuthFailureReason.USER_SUSPENDED, "Niffler user is disabled")
            if response.status_code in {401, 404}:
                raise AuthError(AuthFailureReason.INVALID, "Niffler session is invalid")
            response.raise_for_status()
        except AuthError:
            raise
        except httpx.HTTPError as exc:
            raise AuthError(AuthFailureReason.INVALID, "Niffler authentication service unavailable") from exc

    async def revoke_session(self, raw_cookie: str) -> None:
        self._sessions.pop(raw_cookie, None)
        with sqlite3.connect(self._db_path) as db:
            db.execute("DELETE FROM dramaclaw_sessions WHERE session_id = ?", (raw_cookie,))
            db.commit()


class LocalAuthSession:
    def __init__(self) -> None:
        self._sessions: dict[str, AgentAuthenticatedUser] = {}

    async def create_agent_session(
        self,
        *,
        username: str,
        scopes,
        ttl_seconds: int | None = None,
        agent_kind: str = "agent",
        worker_id: str | None = None,
        parent_session_id: str | None = None,
        current_scope_kind: str = "home",
        current_project_id: str | None = None,
        metadata: dict | None = None,
    ) -> AgentSessionToken:
        session_id = str(ULID())
        token_value = f"local-{ULID()}"
        exp = int(time.time()) + int(ttl_seconds or 2 * 3600)
        normalized_scopes = tuple(scopes or ())
        self._sessions[token_value] = AgentAuthenticatedUser(
            id="local",
            username=username,
            role="owner",
            agent_session_id=session_id,
            agent_kind=agent_kind,
            worker_id=worker_id,
            scopes=normalized_scopes,
            current_scope_kind=current_scope_kind,
            current_project_id=current_project_id,
            parent_session_id=parent_session_id,
        )
        return AgentSessionToken(
            value=token_value,
            session_id=session_id,
            user=username,
            scopes=normalized_scopes,
            exp=exp,
            worker_id=worker_id or "",
            agent_kind=agent_kind,
        )

    async def verify_agent_session(self, token: str) -> dict:
        session = self._sessions.get(token)
        if session is None:
            raise AuthError(AuthFailureReason.INVALID, "agent session not found")
        # CE local agent tokens intentionally do not expire. The single-user
        # trust boundary is local machine ownership; revoke invalidates workers.
        return session.to_legacy_dict()

    async def update_agent_session_scope(
        self,
        token_value: str,
        *,
        scope_kind: str,
        project_id: str | None,
    ) -> None:
        session = self._sessions.get(token_value)
        if session is None:
            raise AuthError(AuthFailureReason.INVALID, "agent session not found")
        self._sessions[token_value] = replace(
            session,
            current_scope_kind=scope_kind,
            current_project_id=project_id,
        )

    async def revoke_agent_session(self, token_value: str) -> None:
        self._sessions.pop(token_value, None)

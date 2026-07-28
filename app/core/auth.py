"""认证与鉴权 — JWT + API Key，操作审计日志。"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger("audit")

_bearer = HTTPBearer(auto_error=False)
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

_ALGORITHM = "HS256"

# 内置角色
ROLE_VIEWER = "viewer"      # 只读：查询数据、知识问答
ROLE_OPERATOR = "operator"  # 操作员：全部对话 + TTS 切换
ROLE_ADMIN = "admin"        # 管理员：全部权限 + RAG 管理

# 需要鉴权的路径前缀（公开的放这里豁免）
_PUBLIC_PATHS = {
    "/", "/health", "/health/deep",
    "/api/auth/login", "/api/auth/status",
    "/api/tts/engines",          # 只读状态，公开
    "/docs", "/openapi.json", "/static",
}
_VIEWER_PATHS = {"/api/stream", "/api/chat", "/api/voice"}
_OPERATOR_PATHS = {"/api/tts/engine"}
_ADMIN_PATHS = {"/api/rag/ingest", "/api/rag/upload"}


def _get_secret() -> str:
    return get_settings().auth_secret


def _get_users() -> dict[str, dict]:
    """从配置返回用户表 {username: {password_hash, role}}。"""
    s = get_settings()
    users: dict[str, dict] = {}
    for entry in s.auth_users.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 3:
            continue
        username, pw_hash, role = parts
        users[username.strip()] = {"password_hash": pw_hash.strip(), "role": role.strip()}
    return users


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(username: str, password: str) -> str | None:
    """验证用户名密码，成功返回角色，失败返回 None。"""
    users = _get_users()
    user = users.get(username)
    if not user:
        return None
    expected = user["password_hash"]
    actual = _hash_password(password)
    if not hmac.compare_digest(expected, actual):
        return None
    return user["role"]


def create_token(username: str, role: str) -> str:
    settings = get_settings()
    payload = {
        "sub": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + settings.auth_token_expire_seconds,
    }
    return jwt.encode(payload, _get_secret(), algorithm=_ALGORITHM)


def decode_token(token: str) -> dict | None:
    try:
        return jwt.decode(token, _get_secret(), algorithms=[_ALGORITHM])
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None


def verify_api_key(api_key: str) -> str | None:
    """验证 API Key，成功返回角色，失败返回 None。"""
    settings = get_settings()
    for entry in settings.auth_api_keys.split(";"):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":")
        if len(parts) != 2:
            continue
        key, role = parts
        if hmac.compare_digest(key.strip(), api_key.strip()):
            return role.strip()
    return None


def _role_level(role: str) -> int:
    return {ROLE_VIEWER: 1, ROLE_OPERATOR: 2, ROLE_ADMIN: 3}.get(role, 0)


def _required_role(path: str, method: str) -> str | None:
    """返回该路径最低需要的角色，None 表示公开。"""
    if method == "OPTIONS":
        return None
    for pub in _PUBLIC_PATHS:
        if path == pub or path.startswith(pub + "/"):
            return None
    for admin in _ADMIN_PATHS:
        if path.startswith(admin):
            return ROLE_ADMIN
    for op in _OPERATOR_PATHS:
        if path.startswith(op):
            return ROLE_OPERATOR
    for viewer in _VIEWER_PATHS:
        if path.startswith(viewer):
            return ROLE_VIEWER
    # 默认需要 viewer（兜底）
    return ROLE_VIEWER


class AuthInfo:
    def __init__(self, username: str, role: str, auth_method: str):
        self.username = username
        self.role = role
        self.auth_method = auth_method

    def __repr__(self):
        return f"AuthInfo(user={self.username}, role={self.role})"


async def get_auth_info(request: Request) -> AuthInfo | None:
    """从请求提取认证信息（不抛异常，由中间件决定是否拒绝）。"""
    # 1. 尝试 Bearer JWT
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:]
        payload = decode_token(token)
        if payload:
            return AuthInfo(payload.get("sub", ""), payload.get("role", ROLE_VIEWER), "jwt")

    # 2. 尝试 API Key header
    api_key = request.headers.get("X-API-Key", "")
    if api_key:
        role = verify_api_key(api_key)
        if role:
            return AuthInfo("api_key", role, "api_key")

    return None


def audit(request: Request, auth: AuthInfo | None, extra: str = "") -> None:
    user = auth.username if auth else "anonymous"
    role = auth.role if auth else "-"
    ip = request.client.host if request.client else "unknown"
    audit_logger.info(
        "[AUDIT] %s %s | user=%s role=%s ip=%s %s",
        request.method,
        request.url.path,
        user,
        role,
        ip,
        extra,
    )

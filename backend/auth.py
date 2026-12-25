"""Multi-user authentication, scrypt password hashing, HMAC-SHA256 JWT tokens, and RBAC dependencies."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request

from .db import DatabaseManager


DEFAULT_LOCAL_USER_ID = "usr_local_operator"
DEFAULT_LOCAL_EMAIL = "local@visionguard.local"


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(txt: str) -> bytes:
    pad = "=" * ((4 - (len(txt) % 4)) % 4)
    return base64.urlsafe_b64decode(txt + pad)


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, expected_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(expected_hex)
        derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


@dataclass(frozen=True)
class AuthUser:
    user_id: str
    email: str
    full_name: str
    role: str
    session_id: Optional[str] = None
    is_anonymous_local: bool = False

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "is_anonymous_local": self.is_anonymous_local,
        }


class AuthManager:
    """Issues and validates signed HS256 JWT tokens backed by database sessions."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.secret = (
            os.getenv("JWT_SECRET")
            or os.getenv("JWT_SECRET_KEY")
            or os.getenv("VISIONGUARD_JWT_SECRET")
            or ""
        ).strip()
        if not self.secret:
            # Ephemeral strong secret when unspecified in local/test runs
            self.secret = secrets.token_hex(32)
        self.ttl_seconds = max(300, int(os.getenv("JWT_TTL_SECONDS", "86400")))
        self.db.ensure_user(
            user_id=DEFAULT_LOCAL_USER_ID,
            email=DEFAULT_LOCAL_EMAIL,
            full_name="Local Operator",
            role="operator",
            password_hash="scrypt$00000000000000000000000000000000$00",
        )

    def issue_token(self, user_row: Dict[str, Any]) -> Dict[str, Any]:
        now = int(time.time())
        exp = now + self.ttl_seconds
        jti = f"ses_{uuid.uuid4().hex[:16]}"
        self.db.create_session(jti, str(user_row["user_id"]), exp)
        header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
        payload = _b64url_encode(
            json.dumps(
                {
                    "sub": user_row["user_id"],
                    "email": user_row["email"],
                    "role": user_row["role"],
                    "jti": jti,
                    "iat": now,
                    "exp": exp,
                },
                separators=(",", ":"),
            ).encode("utf-8")
        )
        signing_input = f"{header}.{payload}".encode("ascii")
        sig = _b64url_encode(hmac.new(self.secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
        return {
            "access_token": f"{header}.{payload}.{sig}",
            "token_type": "bearer",
            "expires_in": self.ttl_seconds,
            "user": AuthUser(
                user_id=str(user_row["user_id"]),
                email=str(user_row["email"]),
                full_name=str(user_row.get("full_name") or "Operator"),
                role=str(user_row.get("role") or "operator"),
                session_id=jti,
            ).to_public_dict(),
        }

    def decode_and_verify_token(self, token: str) -> AuthUser:
        try:
            parts = token.strip().split(".")
            if len(parts) != 3:
                raise ValueError("Malformed JWT")
            signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
            expected_sig = hmac.new(self.secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
            got_sig = _b64url_decode(parts[2])
            if not hmac.compare_digest(expected_sig, got_sig):
                raise ValueError("Invalid JWT signature")
            claims = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Invalid or expired authentication token.") from exc

        now = int(time.time())
        if int(claims.get("exp", 0)) < now:
            raise HTTPException(status_code=401, detail="Authentication token has expired.")
        jti = str(claims.get("jti") or "")
        if not jti or not self.db.is_session_valid(jti, now):
            raise HTTPException(status_code=401, detail="Authentication session revoked or invalid.")
        user_row = self.db.get_user_by_id(str(claims.get("sub") or ""))
        if not user_row or not bool(user_row.get("is_active", 1)):
            raise HTTPException(status_code=401, detail="Account inactive or not found.")
        return AuthUser(
            user_id=str(user_row["user_id"]),
            email=str(user_row["email"]),
            full_name=str(user_row.get("full_name") or "Operator"),
            role=str(user_row.get("role") or "operator"),
            session_id=jti,
        )

    def register(self, email: str, password: str, full_name: str = "Vision Operator") -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        if "@" not in clean_email or "." not in clean_email.split("@", 1)[-1]:
            raise HTTPException(status_code=400, detail="Provide a valid email address.")
        if self.db.get_user_by_email(clean_email):
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        try:
            pw_hash = hash_password(password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        user_row = self.db.create_user(clean_email, full_name or clean_email.split("@")[0], "operator", pw_hash)
        return self.issue_token(user_row)

    def login(self, email: str, password: str) -> Dict[str, Any]:
        clean_email = (email or "").strip().lower()
        user_row = self.db.get_user_by_email(clean_email)
        if not user_row or not verify_password(password, str(user_row.get("password_hash") or "")):
            raise HTTPException(status_code=401, detail="Incorrect email or password.")
        if not bool(user_row.get("is_active", 1)):
            raise HTTPException(status_code=403, detail="User account is disabled.")
        return self.issue_token(user_row)

    def resolve_request_user(self, request: Request, require_auth: bool) -> AuthUser:
        auth_hdr = (request.headers.get("authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            return self.decode_and_verify_token(auth_hdr[7:].strip())
        if require_auth:
            raise HTTPException(status_code=401, detail="Authentication required. Sign in to access this resource.")
        return AuthUser(
            user_id=DEFAULT_LOCAL_USER_ID,
            email=DEFAULT_LOCAL_EMAIL,
            full_name="Local Operator",
            role="operator",
            is_anonymous_local=True,
        )

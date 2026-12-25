"""Private object storage layer supporting Cloudflare R2 (S3 SigV4) and local signed-URL vault."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, Optional


ROOT = Path(__file__).resolve().parent.parent


class StorageManager:
    """Stores private media per user in Cloudflare R2 (S3) or a local private HMAC-signed directory."""

    def __init__(self, signing_secret: Optional[str] = None, local_root: Optional[Path] = None) -> None:
        self.r2_endpoint = (os.getenv("R2_ENDPOINT") or os.getenv("R2_ENDPOINT_URL") or "").strip()
        self.r2_bucket = (os.getenv("R2_BUCKET") or os.getenv("R2_BUCKET_NAME") or "").strip()
        self.r2_access_key = os.getenv("R2_ACCESS_KEY_ID", "").strip()
        self.r2_secret_key = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
        self.r2_region = os.getenv("R2_REGION", "auto").strip() or "auto"
        self.signed_ttl_seconds = max(60, int(os.getenv("SIGNED_URL_TTL_SECONDS", "600")))
        self._signing_secret = (
            signing_secret
            or os.getenv("JWT_SECRET")
            or os.getenv("JWT_SECRET_KEY")
            or os.getenv("VISIONGUARD_JWT_SECRET")
            or secrets.token_hex(32)
        ).encode("utf-8")
        data_dir = os.getenv("VISIONGUARD_DATA_DIR", "").strip()
        default_root = (Path(data_dir) / "private_storage") if data_dir else (ROOT / "datasets" / "private_storage")
        self.local_root = Path(local_root) if local_root is not None else default_root
        self.local_root.mkdir(parents=True, exist_ok=True)
        self._s3 = None
        self.backend_name = "local_signed_vault"

        if self.r2_endpoint and self.r2_bucket and self.r2_access_key and self.r2_secret_key:
            try:
                import boto3  # type: ignore
                from botocore.config import Config  # type: ignore

                self._s3 = boto3.client(
                    "s3",
                    endpoint_url=self.r2_endpoint,
                    aws_access_key_id=self.r2_access_key,
                    aws_secret_access_key=self.r2_secret_key,
                    region_name=self.r2_region,
                    config=Config(signature_version="s3v4"),
                )
                self.backend_name = "cloudflare_r2"
            except ImportError as exc:
                raise RuntimeError(
                    "Cloudflare R2 credentials are configured, but boto3 is not installed. "
                    "Install boto3 from requirements-production.txt."
                ) from exc

    def _safe_local_path(self, object_key: str) -> Path:
        clean_key = object_key.lstrip("/\\").replace("..", "")
        target = (self.local_root / clean_key).resolve()
        root_res = self.local_root.resolve()
        if target != root_res and root_res not in target.parents:
            raise ValueError("Invalid object key path.")
        return target

    def put_bytes(self, user_id: str, category: str, filename: str, data: bytes, content_type: str = "application/octet-stream") -> Dict[str, Any]:
        safe_name = Path(filename or "object.bin").name
        object_key = f"users/{user_id}/{category}/{int(time.time())}_{secrets.token_hex(4)}_{safe_name}"
        if self._s3 is not None:
            self._s3.put_object(
                Bucket=self.r2_bucket,
                Key=object_key,
                Body=data,
                ContentType=content_type,
                ACL="private",
            )
            return {"storage_backend": "cloudflare_r2", "object_key": object_key, "size_bytes": len(data)}

        dest = self._safe_local_path(object_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return {"storage_backend": "local_signed_vault", "object_key": object_key, "size_bytes": len(data), "local_path": str(dest)}

    def put_file(self, user_id: str, category: str, src_path: Path, filename: Optional[str] = None, content_type: str = "video/mp4") -> Dict[str, Any]:
        raw = Path(src_path).read_bytes()
        return self.put_bytes(user_id=user_id, category=category, filename=filename or Path(src_path).name, data=raw, content_type=content_type)

    def materialize_to_temp(self, object_key: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if self._s3 is not None:
            self._s3.download_file(self.r2_bucket, object_key, str(dest_path))
            return dest_path
        src = self._safe_local_path(object_key)
        if not src.exists():
            raise FileNotFoundError(f"Stored private object missing: {object_key}")
        dest_path.write_bytes(src.read_bytes())
        return dest_path

    def create_signed_token(self, user_id: str, object_key: str, ttl_seconds: Optional[int] = None) -> str:
        exp = int(time.time()) + int(ttl_seconds or self.signed_ttl_seconds)
        payload_b64 = base64.urlsafe_b64encode(
            json.dumps({"uid": user_id, "key": object_key, "exp": exp}, separators=(",", ":")).encode("utf-8")
        ).rstrip(b"=").decode("ascii")
        sig = hmac.new(self._signing_secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload_b64}.{sig}"

    def verify_signed_token(self, token: str) -> Dict[str, Any]:
        try:
            payload_b64, sig_hex = token.split(".", 1)
            expected = hmac.new(self._signing_secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, sig_hex):
                raise ValueError("Bad storage signature")
            pad = "=" * ((4 - (len(payload_b64) % 4)) % 4)
            data = json.loads(base64.urlsafe_b64decode(payload_b64 + pad).decode("utf-8"))
        except Exception as exc:
            raise PermissionError("Invalid private storage download token.") from exc
        if int(data.get("exp", 0)) < int(time.time()):
            raise PermissionError("Signed download URL expired.")
        return data

    def get_signed_download_url(self, user_id: str, object_key: str, ttl_seconds: Optional[int] = None) -> str:
        if self._s3 is not None:
            return str(
                self._s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.r2_bucket, "Key": object_key},
                    ExpiresIn=int(ttl_seconds or self.signed_ttl_seconds),
                )
            )
        tok = self.create_signed_token(user_id=user_id, object_key=object_key, ttl_seconds=ttl_seconds)
        return f"/api/storage/signed/{tok}"

    def read_local_object_for_token(self, token: str) -> tuple[Path, str]:
        claims = self.verify_signed_token(token)
        key = str(claims["key"])
        target = self._safe_local_path(key)
        if not target.exists():
            raise FileNotFoundError(f"Stored private object not found: {key}")
        return target, target.name

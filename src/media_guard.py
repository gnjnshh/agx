"""Fail-closed binary media attachment validator for staged agx-media build.

Supports Google Scotty uploadable types verified in `agx_cli.py`:
PNG, JPEG, WEBP, and PDF (`<= 20 MiB` per file, max 5 files per call).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

MAX_MEDIA_BYTES: int = 20 * 1024 * 1024  # 20 MiB (matches agx_cli.MAX_MEDIA_UPLOAD_BYTES)
MAX_MEDIA_COUNT: int = 5

ALLOWED_EXT_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}

BLOCKED_DIR_SUBSTRINGS: tuple[str, ...] = ("opencode",)
BLOCKED_DIR_NAMES: tuple[str, ...] = (".git", "mcp_relays", "node_modules")
PRIVATE_DIR_NAMES: frozenset[str] = frozenset({"downloads", "desktop", "documents"})

BLOCKED_FILE_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^\.env(\..+)?$|\.env$)", re.IGNORECASE),
    re.compile(r"\.(pem|key|pfx|p12|crt|cer|jks|keystore|exe|dll|ps1|bat|cmd|pyd|so|whl)$", re.IGNORECASE),
    re.compile(r"(credentials|secret|cookies|cookie\.txt|rclone\.conf|hf_keys\.txt)", re.IGNORECASE),
    re.compile(r"(token.*\.json$|service_account.*\.json$)", re.IGNORECASE),
)


class MediaValidationError(ValueError):
    """Raised when an attachment violates size, path, type, or privacy rules."""


def _detect_magic_mime(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    return None


def validate_media_paths(
    paths: Sequence[str],
    *,
    allow_private_dirs: bool = False,
) -> list[tuple[Path, str]]:
    """Validate absolute attachment paths without reading full payloads into RAM."""
    if not paths:
        return []
    if len(paths) > MAX_MEDIA_COUNT:
        raise MediaValidationError(
            f"Too many attachments ({len(paths)} > max {MAX_MEDIA_COUNT})."
        )

    validated: list[tuple[Path, str]] = []
    for raw in paths:
        s = str(raw or "").strip()
        if not s:
            raise MediaValidationError("Empty attachment path.")
        p = Path(s)
        if not p.is_absolute():
            raise MediaValidationError(
                f"Attachment path must be absolute (relative path rejected): {s}"
            )
        if not p.exists():
            raise MediaValidationError(f"Attachment file not found: {s}")
        if p.is_dir():
            raise MediaValidationError(f"Attachment path is a directory: {s}")

        resolved = p.resolve(strict=True)
        parts_low = [part.lower() for part in resolved.parts]
        for dp in parts_low[:-1]:
            if any(sub in dp for sub in BLOCKED_DIR_SUBSTRINGS):
                raise MediaValidationError(f"Blocked excluded directory (opencode boundary): {resolved}")
            if dp in BLOCKED_DIR_NAMES:
                raise MediaValidationError(f"Blocked excluded directory {dp!r}: {resolved}")
            if not allow_private_dirs and dp in PRIVATE_DIR_NAMES:
                raise MediaValidationError(
                    f"Blocked private user folder {dp!r} (pass allow_private_dirs=true to override): {resolved}"
                )

        name = resolved.name
        if any(sub in name.lower() for sub in BLOCKED_DIR_SUBSTRINGS):
            raise MediaValidationError(f"Blocked excluded path (opencode boundary): {resolved}")
        for rx in BLOCKED_FILE_REGEXES:
            if rx.search(name):
                raise MediaValidationError(f"Blocked sensitive/executable file pattern: {resolved}")

        ext = resolved.suffix.lower()
        expected_mime = ALLOWED_EXT_MIME.get(ext)
        if expected_mime is None:
            allowed_list = ", ".join(sorted(ALLOWED_EXT_MIME))
            raise MediaValidationError(
                f"Unsupported attachment extension {ext!r} (Scotty accepts: {allowed_list}): {resolved}"
            )

        size_bytes = resolved.stat().st_size
        if size_bytes <= 0:
            raise MediaValidationError(f"Attachment file is empty: {resolved}")
        if size_bytes > MAX_MEDIA_BYTES:
            raise MediaValidationError(
                f"Attachment exceeds {MAX_MEDIA_BYTES // (1024 * 1024)} MiB cap ({size_bytes} bytes): {resolved}"
            )

        with resolved.open("rb") as fh:
            head = fh.read(32)
        magic_mime = _detect_magic_mime(head)
        if magic_mime != expected_mime:
            raise MediaValidationError(
                f"Magic-byte mismatch for {resolved}: extension implies {expected_mime}, bytes indicate {magic_mime!r}."
            )

        validated.append((resolved, expected_mime))
    return validated


def load_media_items(
    paths: Sequence[str],
    *,
    allow_private_dirs: bool = False,
) -> list[dict[str, Any]]:
    """Validate and load approved PNG/JPEG/WEBP/PDF attachments for `upload_media_attachments`."""
    validated = validate_media_paths(paths, allow_private_dirs=allow_private_dirs)
    items: list[dict[str, Any]] = []
    for resolved, mime in validated:
        raw = resolved.read_bytes()
        if len(raw) > MAX_MEDIA_BYTES:
            raise MediaValidationError(f"Attachment grew beyond 20 MiB cap during read: {resolved}")
        items.append(
            {
                "kind": "media",
                "ref": str(resolved),
                "filename": resolved.name,
                "mime_type": mime,
                "bytes": len(raw),
                "data": raw,
            }
        )
    return items

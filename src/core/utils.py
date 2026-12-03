"""Pure deterministic core utilities (atomic JSON, canonical digests, UTC timestamps)."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import uuid

TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}
WAITING = {"WAITING_RESOURCES", "WAITING_CAPABILITY"}
STAGES = {f"S{i}" for i in range(8)}


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: object, *, compact: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        formatting = {"separators": (",", ":")} if compact else {"indent": 2}
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False, **formatting) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def slug(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("Use a canonical campaign/target identifier (letters, digits, _, - or .)")
    return value


def input_attempt(task: dict) -> int:
    return int(task.get('attempt', 1)) + int((task.get('job') or {}).get('status') == 'FAILED')

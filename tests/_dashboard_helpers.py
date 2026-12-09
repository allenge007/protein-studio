"""Shared HTTP test helpers for dashboard API and round regression tests."""
from __future__ import annotations

import json
import urllib.request


def _post_json(
    url: str,
    payload: dict,
    *,
    token: str | None = None,
    origin: str | None = None,
    content_type: str = "application/json",
) -> dict:
    headers = {"Content-Type": content_type}
    if token is not None:
        headers["X-Studio-Token"] = token
    if origin is not None:
        headers["Origin"] = origin
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    return json.loads(urllib.request.urlopen(req, timeout=5).read().decode())

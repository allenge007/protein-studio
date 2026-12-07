"""Stdlib HTTP client for an external compute-hub GPU scheduler daemon."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_HUB_URL = "http://127.0.0.1:8771"
DEFAULT_TOKEN_FILE = Path.home() / ".config/ai-infra/compute-hub/auth.token"


class ComputeHubError(RuntimeError):
    """Raised on HTTP or transport errors talking to compute-hub."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class ComputeHubClient:
    """Zero-dependency HTTP/JSON client for compute-hub REST endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        token: str | None = None,
        token_file: str | Path | None = None,
        timeout: float = 30.0,
    ):
        raw_url = base_url or os.environ.get("COMPUTE_HUB_URL") or DEFAULT_HUB_URL
        self.base_url = str(raw_url).rstrip("/")
        self.timeout = float(timeout)
        env_token_file = os.environ.get("COMPUTE_HUB_TOKEN_FILE")
        resolved_tf = token_file or env_token_file
        self.token_file = Path(resolved_tf).expanduser() if resolved_tf else DEFAULT_TOKEN_FILE
        self._explicit_token = token

    def _resolve_token(self) -> str:
        if self._explicit_token is not None:
            return str(self._explicit_token).strip()
        env_tok = os.environ.get("COMPUTE_HUB_TOKEN")
        if env_tok:
            return env_tok.strip()
        for cand in (self.token_file, DEFAULT_TOKEN_FILE):
            if cand.is_file():
                try:
                    return cand.read_text(encoding="utf-8").strip()
                except OSError:
                    continue
        return ""

    def _req(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        auth: bool = True,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            q = {
                k: ("true" if v is True else ("false" if v is False else str(v)))
                for k, v in params.items()
                if v is not None
            }
            if q:
                url = f"{url}?{urllib.parse.urlencode(q)}"

        headers: dict[str, str] = {"Accept": "application/json"}
        if auth:
            tok = self._resolve_token()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"

        data: bytes | None = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(url, data=data, method=method.upper(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout if timeout is None else float(timeout)) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                detail = str(exc)
            raise ComputeHubError(
                f"compute-hub {method} {path} returned HTTP {exc.code}: {detail}",
                status_code=int(exc.code),
            ) from exc
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            raise ComputeHubError(f"compute-hub {method} {path} failed: {exc}", status_code=None) from exc

    def health(self) -> dict[str, Any]:
        return dict(self._req("GET", "/health", auth=False, timeout=min(5.0, self.timeout)))

    def is_reachable(self) -> bool:
        try:
            return bool(self.health().get("ok"))
        except ComputeHubError:
            return False

    def list_pools(self) -> dict[str, Any]:
        return dict(self._req("GET", "/v1/pools"))

    def set_pool_mode(self, provider_id: str, mode: str) -> dict[str, Any]:
        pid = urllib.parse.quote(provider_id, safe="")
        return dict(self._req("POST", f"/v1/pools/{pid}/mode", body={"mode": mode}))

    def pool_action(self, provider_id: str, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        pid = urllib.parse.quote(provider_id, safe="")
        return dict(self._req("POST", f"/v1/pools/{pid}/action", body={"action": action, "params": params or {}}))

    def list_gpus(
        self,
        *,
        min_vram_gb: float = 0.0,
        provider_id: str | None = None,
        env_id: str | None = None,
        refresh: bool = False,
        cache_only: bool = False,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "min_vram_gb": min_vram_gb,
            "provider_id": provider_id,
            "env_id": env_id,
            "refresh": (False if cache_only else refresh),
        }
        if cache_only:
            params["cache_only"] = True
        res = self._req("GET", "/v1/gpus", params=params)
        return list((res or {}).get("gpus") or [])

    def list_envs(self) -> dict[str, Any]:
        return dict(self._req("GET", "/v1/envs"))

    def list_storage(self) -> dict[str, Any]:
        return dict(self._req("GET", "/v1/storage"))

    def list_leases(self) -> list[dict[str, Any]]:
        res = self._req("GET", "/v1/leases")
        return list((res or {}).get("leases") or [])

    def submit_job(
        self,
        *,
        tenant: str,
        project_id: str,
        command: str,
        env_id: str | None = None,
        requested_vram_gb: float = 0.0,
        preferred_provider: str | None = None,
        workdir_path: str | Path | None = None,
        workdir_tar_b64: str | None = None,
        auto_cleanup_on_fetch: bool = True,
        meta: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tenant": tenant,
            "project_id": project_id,
            "command": command,
            "env_id": env_id,
            "requested_vram_gb": float(requested_vram_gb),
            "preferred_provider": preferred_provider,
            "workdir_path": str(workdir_path) if workdir_path is not None else None,
            "workdir_tar_b64": workdir_tar_b64,
            "auto_cleanup_on_fetch": bool(auto_cleanup_on_fetch),
            "meta": meta or {},
        }
        if idempotency_key is not None:
            payload["idempotency_key"] = str(idempotency_key)
        return dict(self._req("POST", "/v1/jobs", body=payload, timeout=max(60.0, self.timeout)))

    def poll_job(self, job_id: str) -> dict[str, Any]:
        jid = urllib.parse.quote(job_id, safe="")
        return dict(self._req("GET", f"/v1/jobs/{jid}"))

    def tail_logs(self, job_id: str, lines: int = 80) -> str:
        jid = urllib.parse.quote(job_id, safe="")
        res = self._req("GET", f"/v1/jobs/{jid}/logs", params={"lines": int(lines)})
        return str((res or {}).get("logs") or "")

    def fetch_artifacts(
        self,
        job_id: str,
        *,
        dest_dir: str | Path | None = None,
        ack_cleanup: bool = True,
    ) -> dict[str, Any]:
        jid = urllib.parse.quote(job_id, safe="")
        return dict(
            self._req(
                "GET",
                f"/v1/jobs/{jid}/artifacts",
                params={
                    "dest_dir": str(dest_dir) if dest_dir is not None else None,
                    "ack_cleanup": ack_cleanup,
                },
                timeout=max(120.0, self.timeout),
            )
        )

    def ack_cleanup(self, job_id: str) -> dict[str, Any]:
        jid = urllib.parse.quote(job_id, safe="")
        return dict(self._req("POST", f"/v1/jobs/{jid}/ack-cleanup"))

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        jid = urllib.parse.quote(job_id, safe="")
        return dict(self._req("POST", f"/v1/jobs/{jid}/cancel"))

    def run_gc(self, *, provider_id: str | None = None, dry_run: bool = False) -> dict[str, Any]:
        return dict(self._req("POST", "/v1/gc", body={"provider_id": provider_id, "dry_run": bool(dry_run)}))

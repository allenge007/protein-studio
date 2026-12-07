"""Composite compute backend routing Flywheel jobs across any number of independent providers."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import time
from typing import Any

from src.core.store import utc_now
from .protocol import ComputeProvider


class _CompositeMonitorProxy:
    """Provides .state compatibility for preview_server /api/flywheel/probe-cluster."""

    def __init__(self, state_path: Path):
        self.state_path = Path(state_path)
        self.state: dict[str, Any] = {
            "cluster_name": "hybrid-compute-cluster",
            "updated_at": None,
            "nodes": [],
        }

    def update(self, nodes: list[dict[str, Any]], *, probe_duration_sec: float) -> dict[str, Any]:
        self.state = {
            "cluster_name": "hybrid-compute-cluster",
            "updated_at": utc_now(),
            "probe_duration_sec": round(probe_duration_sec, 2),
            "nodes": nodes,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_name(f".{self.state_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)
        return self.state


class CompositeComputeBackend:
    """Merges GPUs and persists cluster_state across pluggable providers with isolated error domains."""

    def __init__(
        self,
        project_root: Path,
        store: Any,
        providers: list[ComputeProvider],
        *,
        state_dir: Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.store = store
        self.providers: list[ComputeProvider] = list(providers)
        self._by_id: dict[str, ComputeProvider] = {p.provider_id: p for p in self.providers}
        sdir = state_dir or (self.project_root / "runs/_flywheel/cluster_state")
        self.monitor = _CompositeMonitorProxy(sdir / "cluster_state.json")

    def _provider_for_job(self, job: dict[str, Any]) -> ComputeProvider:
        try:
            payload = json.loads(job.get("payload_json") or "{}")
        except ValueError:
            payload = {}
        pid = str(payload.get("provider_id") or "").strip()
        if pid:
            if pid in self._by_id:
                return self._by_id[pid]
            raise KeyError(f"Compute provider {pid!r} unavailable for job {job.get('job_id')}")
        if payload.get("hub_job_id"):
            if "compute_hub" in self._by_id:
                return self._by_id["compute_hub"]
            for p in self.providers:
                if p.__class__.__name__ == "ComputeHubProvider":
                    return p
            raise KeyError(f"ComputeHub provider unavailable for job {job.get('job_id')} hub_job_id")
        # Backward compatibility: legacy jobs created before provider_id belong to ssh_cluster or first provider.
        if "ssh_cluster" in self._by_id:
            return self._by_id["ssh_cluster"]
        if not self.providers:
            raise RuntimeError("No compute providers configured")
        return self.providers[0]

    def probe_gpus(self, *, persist: bool = True) -> list[dict[str, Any]]:
        t0 = time.monotonic()
        merged_gpus: list[dict[str, Any]] = []
        merged_nodes: list[dict[str, Any]] = []
        for prov in self.providers:
            try:
                try:
                    params = inspect.signature(prov.probe_gpus).parameters
                    accepts_persist = ("persist" in params) or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                except (TypeError, ValueError):
                    accepts_persist = False
                gpus = prov.probe_gpus(persist=persist) if accepts_persist else prov.probe_gpus()
                for g in gpus:
                    g.setdefault("provider_id", prov.provider_id)
                merged_gpus.extend(gpus)
                merged_nodes.extend(prov.cluster_state_nodes())
            except Exception:
                # Fail-soft per provider: an expired/unreachable cloud runtime must never block other nodes.
                continue
        if persist:
            self.monitor.update(merged_nodes, probe_duration_sec=time.monotonic() - t0)
        return merged_gpus

    def recover_pending_dispatch(self, job: dict[str, Any]) -> dict[str, Any] | None:
        try:
            payload = json.loads(job.get("payload_json") or "{}")
            if not isinstance(payload, dict):
                payload = {}
        except (ValueError, TypeError):
            payload = {}
        pid = str(payload.get("provider_id") or "").strip()
        candidates: list[ComputeProvider] = []
        seen_provs: set[int] = set()
        if pid:
            hint = self._by_id.get(pid)
            if hint is not None and hasattr(hint, "recover_pending_dispatch"):
                candidates.append(hint)
                seen_provs.add(id(hint))
        hub_first: list[ComputeProvider] = []
        others: list[ComputeProvider] = []
        for prov in self.providers:
            if id(prov) in seen_provs or not hasattr(prov, "recover_pending_dispatch"):
                continue
            seen_provs.add(id(prov))
            if prov.provider_id == "compute_hub" or prov.__class__.__name__ == "ComputeHubProvider":
                hub_first.append(prov)
            else:
                others.append(prov)
        candidates.extend(hub_first)
        candidates.extend(others)
        blocked_res: dict[str, Any] | None = None
        for prov in candidates:
            res = prov.recover_pending_dispatch(job)
            if res is None:
                continue
            st = str(res.get("status") or "").upper()
            if st in {"RUNNING", "FAILED"}:
                raw_payload = res.get("payload_json") or job.get("payload_json") or "{}"
                try:
                    pl = json.loads(raw_payload)
                    if not isinstance(pl, dict):
                        pl = {}
                except (ValueError, TypeError):
                    pl = {}
                pl["provider_id"] = prov.provider_id
                res = dict(res)
                res["payload_json"] = json.dumps(pl, ensure_ascii=False)
                return res
            if st == "BLOCKED" and blocked_res is None:
                blocked_res = res
        return blocked_res

    def gpu_supports_dispatch_recovery(self, gpu: dict[str, Any] | None) -> bool:
        if not gpu:
            return False
        pid = str(gpu.get("provider_id") or "")
        prov = self._by_id.get(pid)
        if prov is None:
            if not self.providers:
                return False
            prov = self.providers[0]
        return hasattr(prov, "recover_pending_dispatch")

    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        pid = str(gpu.get("provider_id") or "")
        prov = self._by_id.get(pid)
        if prov is None:
            if not self.providers:
                raise RuntimeError("No compute providers available")
            prov = self.providers[0]
            pid = prov.provider_id
        res = prov.dispatch_job(job, gpu)
        if str(res.get("status") or "").upper() != "BLOCKED":
            raw_payload = res.get("payload_json") or job.get("payload_json") or "{}"
            try:
                pl = json.loads(raw_payload)
                if not isinstance(pl, dict):
                    pl = {}
            except (ValueError, TypeError):
                pl = {}
            pl["provider_id"] = pid
            res = dict(res)
            res["payload_json"] = json.dumps(pl, ensure_ascii=False)
        return res

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        return self._provider_for_job(job).inspect_job(job)

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        return self._provider_for_job(job).collect_and_score(job, scratch_dir)

    def cleanup_remote(self, job: dict[str, Any]) -> None:
        self._provider_for_job(job).cleanup_remote(job)

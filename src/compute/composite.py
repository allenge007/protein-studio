"""Composite compute backend routing Flywheel jobs across any number of independent providers."""
from __future__ import annotations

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
        pid = payload.get("provider_id")
        if pid and pid in self._by_id:
            return self._by_id[pid]
        # Backward compatibility: legacy jobs created before provider_id belong to ssh_cluster or first provider.
        if "ssh_cluster" in self._by_id:
            return self._by_id["ssh_cluster"]
        if not self.providers:
            raise RuntimeError("No compute providers configured")
        return self.providers[0]

    def probe_gpus(self) -> list[dict[str, Any]]:
        t0 = time.monotonic()
        merged_gpus: list[dict[str, Any]] = []
        merged_nodes: list[dict[str, Any]] = []
        for prov in self.providers:
            try:
                gpus = prov.probe_gpus()
                for g in gpus:
                    g.setdefault("provider_id", prov.provider_id)
                merged_gpus.extend(gpus)
                merged_nodes.extend(prov.cluster_state_nodes())
            except Exception:
                # Fail-soft per provider: an expired/unreachable cloud runtime must never block other nodes.
                continue
        self.monitor.update(merged_nodes, probe_duration_sec=time.monotonic() - t0)
        return merged_gpus

    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        pid = str(gpu.get("provider_id") or "")
        prov = self._by_id.get(pid)
        if prov is None:
            if not self.providers:
                raise RuntimeError("No compute providers available")
            prov = self.providers[0]
            pid = prov.provider_id
        res = prov.dispatch_job(job, gpu)
        raw_payload = res.get("payload_json") or job.get("payload_json") or "{}"
        try:
            pl = json.loads(raw_payload)
        except ValueError:
            pl = {}
        pl["provider_id"] = pid
        res["payload_json"] = json.dumps(pl, ensure_ascii=False)
        return res

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        return self._provider_for_job(job).inspect_job(job)

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        return self._provider_for_job(job).collect_and_score(job, scratch_dir)

    def cleanup_remote(self, job: dict[str, Any]) -> None:
        self._provider_for_job(job).cleanup_remote(job)

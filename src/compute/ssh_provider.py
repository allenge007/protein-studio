"""SSH cluster compute provider adapter wrapping ClusterComputeBackend cleanly."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any


class SSHClusterProvider:
    """Thin ComputeProvider wrapper around the existing SSH ClusterComputeBackend."""

    def __init__(
        self,
        project_root: Path,
        store: Any,
        *,
        provider_id: str = "ssh_cluster",
        min_vram_gb: float = 0.0,
        provider_priority: int = 0,
        cluster_cfg_path: Path | None = None,
        executors_cfg_path: Path | None = None,
        state_dir: Path | None = None,
    ):
        from src.worker.engines import ClusterComputeBackend

        self.provider_id = provider_id
        self.min_vram_gb = float(min_vram_gb)
        self.provider_priority = int(provider_priority)
        self.backend = ClusterComputeBackend(
            project_root,
            store,
            cluster_cfg_path=cluster_cfg_path,
            executors_cfg_path=executors_cfg_path,
            state_dir=state_dir,
        )

    def probe_gpus(self, *, persist: bool = True) -> list[dict[str, Any]]:
        if not self.backend.available:
            return []
        try:
            params = inspect.signature(self.backend.probe_gpus).parameters
            accepts_persist = ("persist" in params) or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_persist = False
        gpus = self.backend.probe_gpus(persist=persist) if accepts_persist else self.backend.probe_gpus()
        for g in gpus:
            g["provider_id"] = self.provider_id
            g.setdefault("min_vram_gb", self.min_vram_gb)
            g.setdefault("provider_priority", self.provider_priority)
        return gpus

    def cluster_state_nodes(self) -> list[dict[str, Any]]:
        if not self.backend.available or self.backend.monitor is None:
            return []
        nodes = list(self.backend.monitor.state.get("nodes") or [])
        out: list[dict[str, Any]] = []
        for n in nodes:
            item = dict(n)
            item.setdefault("provider_id", self.provider_id)
            out.append(item)
        return out

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        return self.backend.inspect_job(job)

    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        return self.backend.dispatch_job(job, gpu)

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        return self.backend.collect_and_score(job, scratch_dir)

    def cleanup_remote(self, job: dict[str, Any]) -> None:
        self.backend.cleanup_remote(job)


def build_ssh_provider(
    project_root: Path,
    store: Any,
    provider_id: str,
    cfg: dict[str, Any],
) -> SSHClusterProvider | None:
    cluster_cfg = (project_root / cfg["cluster_config"]) if cfg.get("cluster_config") else None
    executors_cfg = (project_root / cfg["executors_config"]) if cfg.get("executors_config") else None
    prov = SSHClusterProvider(
        project_root,
        store,
        provider_id=provider_id,
        min_vram_gb=float(cfg.get("min_vram_gb") or 0.0),
        provider_priority=int(cfg.get("priority") or 0),
        cluster_cfg_path=cluster_cfg,
        executors_cfg_path=executors_cfg,
    )
    if not prov.backend.available:
        return None
    return prov

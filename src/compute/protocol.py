"""Compute provider protocol, registry, and configuration-driven builder."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import yaml


@runtime_checkable
class ComputeProvider(Protocol):
    """Unified interface for heterogeneous GPU compute backends (compute-hub, SSH)."""

    provider_id: str

    def probe_gpus(self) -> list[dict[str, Any]]: ...
    def cluster_state_nodes(self) -> list[dict[str, Any]]: ...
    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]: ...
    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]: ...
    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]: ...
    def cleanup_remote(self, job: dict[str, Any]) -> None: ...


ProviderFactory = Callable[[Path, Any, str, dict[str, Any]], ComputeProvider | None]
_PROVIDERS: dict[str, ProviderFactory] = {}


def register_provider(kind: str, factory: ProviderFactory) -> None:
    """Register a compute provider factory under a short kind name."""
    _PROVIDERS[str(kind).strip().lower()] = factory


def _ensure_builtin_providers() -> None:
    if "compute_hub" not in _PROVIDERS:
        from .hub_provider import build_compute_hub_provider
        register_provider("compute_hub", build_compute_hub_provider)
    if "ssh_cluster" not in _PROVIDERS:
        from .ssh_provider import build_ssh_provider
        register_provider("ssh_cluster", build_ssh_provider)


def build_compute_backend(
    project_root: Path,
    store: Any,
    *,
    config_path: Path | None = None,
    state_dir: Path | None = None,
):
    """Build a CompositeComputeBackend from configs/local/settings.yaml or compute_providers.yaml."""
    from .composite import CompositeComputeBackend
    from src.core.config import load_local_settings

    _ensure_builtin_providers()
    project_root = Path(project_root).resolve()
    cfg_p = Path(config_path) if config_path else (project_root / "configs/local/compute_providers.yaml")
    unified_settings = project_root / "configs/local/settings.yaml"
    local_settings = load_local_settings(project_root) if config_path is None else None

    providers: list[ComputeProvider] = []
    if cfg_p.is_file():
        doc = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
        for entry in doc.get("providers") or ():
            if not isinstance(entry, dict) or not entry.get("enabled", True):
                continue
            kind = str(entry.get("kind") or "").strip().lower()
            pid = str(entry.get("id") or kind).strip()
            factory = _PROVIDERS.get(kind)
            if factory is None:
                raise ValueError(f"Unsupported compute provider kind: {kind!r}")
            eff_entry = dict(entry)
            if kind == "compute_hub" and local_settings and unified_settings.is_file():
                eff_entry["url"] = local_settings["compute_hub_url"]
                if local_settings.get("compute_hub_token_file"):
                    eff_entry.setdefault("token_file", local_settings["compute_hub_token_file"])
                eff_entry.setdefault("project_id", local_settings["project_id"])
            prov = factory(project_root, store, pid, eff_entry)
            if prov is not None:
                providers.append(prov)
    elif unified_settings.is_file() and local_settings:
        hub_prov = _PROVIDERS["compute_hub"](
            project_root,
            store,
            "compute_hub",
            {
                "enabled": True,
                "url": local_settings["compute_hub_url"],
                "token_file": local_settings.get("compute_hub_token_file") or None,
                "project_id": local_settings["project_id"],
            },
        )
        if hub_prov is not None:
            providers.append(hub_prov)
    elif os.environ.get("COMPUTE_HUB_URL"):
        hub_prov = _PROVIDERS["compute_hub"](
            project_root,
            store,
            "compute_hub",
            {"enabled": True, "url": os.environ["COMPUTE_HUB_URL"]},
        )
        if hub_prov is not None:
            providers.append(hub_prov)
    else:
        default_ssh = _PROVIDERS["ssh_cluster"](project_root, store, "ssh_cluster", {"enabled": True})
        if default_ssh is not None:
            providers.append(default_ssh)

    return CompositeComputeBackend(
        project_root,
        store,
        providers,
        state_dir=state_dir,
    )

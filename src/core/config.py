"""Protocol, engine, and campaign profile configuration loaders."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml

DEFAULT_PROFILE_ID = "generic_protein_workflow"
DEFAULT_MOLECULE_TYPES = ("VHH", "minibinder", "peptide", "scaffold")

DEFAULT_IMMUTABLE_REFEREE_PATHS = (
    "src/science/scoring/esmfold2_runner.py",
    "src/science/scoring/metrics.py",
    "src/science/gate/submit_gate.py",
)

DEFAULT_TARGET_RULES: dict[str, tuple[str, int, int, float | None, float]] = {
    "EGFR": ("VHH", 100, 150, 0.3588, 19.0),
    "TNFA": ("VHH", 100, 150, 0.5368, 17.0),
    "GLP1R": ("VHH", 100, 150, 0.3490, 20.5),
    "TFR1": ("VHH", 100, 150, 0.1489, 21.5),
    "TNFR1": ("VHH", 100, 150, 0.6761, 17.0),
    "TL1A": ("minibinder", 40, 100, 0.5238, 17.5),
    "IL7RA": ("minibinder", 40, 100, 0.5000, 17.0),
}


def load_protocol_config(project_root: Path) -> dict[str, Any]:
    path = Path(project_root).resolve() / "configs/protocol.yaml"
    if path.is_file():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def load_engines_config(project_root: Path) -> dict[str, Any]:
    path = Path(project_root).resolve() / "configs/engines.yaml"
    if path.is_file():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def immutable_referee_paths(project_root: Path | None = None) -> tuple[str, ...]:
    if project_root is not None:
        proto = load_protocol_config(project_root)
        items = proto.get("immutable_referee_paths")
        if isinstance(items, list) and items:
            return tuple(str(x).strip().lstrip("./") for x in items if str(x).strip())
    return DEFAULT_IMMUTABLE_REFEREE_PATHS


def validate_profile_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", str(value or "")):
        raise ValueError("Use a canonical profile identifier (letters, digits, _, - or .)")
    return value


def profile_file(project: Path, profile_id: str) -> Path:
    validate_profile_id(profile_id)
    root = Path(project).resolve()
    direct = root / "configs/profiles" / f"{profile_id}.yaml"
    if direct.is_file():
        return direct
    nested = root / "configs/profiles" / profile_id / "profile.yaml"
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Workflow profile not found: {profile_id}")


def normalize_profile(raw: dict | None, *, fallback_id: str = DEFAULT_PROFILE_ID) -> dict[str, Any]:
    data = dict(raw or {})
    pid = str(data.get("profile_id") or data.get("campaign") or fallback_id)
    molecules = list(data.get("allowed_molecule_types") or ()) or ["VHH", "minibinder"]
    targets = dict(data.get("targets") or {})
    target_mode = str(data.get("target_mode") or "open")
    if target_mode not in {"preset", "open"}:
        raise ValueError(f"Unsupported profile target_mode: {target_mode}")
    kind = str(data.get("kind") or ("competition" if target_mode == "preset" else "workflow"))
    stages = list(data.get("enabled_stages") or [f"S{i}" for i in range(8)])
    return {
        **data,
        "profile_id": pid,
        "campaign": str(data.get("campaign") or pid),
        "kind": kind,
        "display_name": str(data.get("display_name") or pid),
        "description": str(data.get("description") or ""),
        "target_mode": target_mode,
        "allowed_molecule_types": molecules,
        "enabled_stages": stages,
        "targets": targets,
        "protocol": dict(data.get("protocol") or {}),
        "prompt_overlay": str(data.get("prompt_overlay") or "").strip(),
    }


def load_profile(project: Path, profile_id: str) -> dict[str, Any]:
    path = profile_file(project, profile_id)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Profile YAML must define a mapping: {path}")
    return normalize_profile(raw, fallback_id=profile_id)


def load_profile_if_exists(project: Path, profile_id: str | None) -> dict[str, Any]:
    if not profile_id:
        return normalize_profile({}, fallback_id=DEFAULT_PROFILE_ID)
    try:
        return load_profile(project, profile_id)
    except FileNotFoundError:
        return normalize_profile({"profile_id": profile_id, "target_mode": "open"}, fallback_id=profile_id)


def effective_profile_config(manifest_or_frozen: dict | Path, campaign_id: str | None = None) -> dict[str, Any]:
    """Read frozen workflow profile content from a run manifest/config map, or load from project Path."""
    if isinstance(manifest_or_frozen, (Path, str)):
        return load_profile_if_exists(Path(manifest_or_frozen), campaign_id or "changjiang_2026")
    frozen = (
        manifest_or_frozen.get("effective_scientific_configs")
        if "effective_scientific_configs" in manifest_or_frozen
        else manifest_or_frozen
    ) or {}
    pid = campaign_id or manifest_or_frozen.get("profile_id") or manifest_or_frozen.get("campaign")
    if pid:
        for namespace in ("configs/profiles", "configs/campaigns"):
            key = f"{namespace}/{pid}.yaml"
            if key in frozen and isinstance(frozen[key], dict):
                return dict(frozen[key].get("content") or {})
    for namespace in ("configs/profiles/", "configs/campaigns/"):
        for key, value in frozen.items():
            if key.startswith(namespace) and isinstance(value, dict):
                return dict(value.get("content") or {})
    return {}


def target_binder_length_range(profile: dict | None, target_id: str) -> list[int]:
    data = profile or {}
    targets = data.get("targets") or {}
    if isinstance(targets.get(target_id), dict) and targets[target_id].get("binder_length_range"):
        return list(targets[target_id]["binder_length_range"])
    if target_id in DEFAULT_TARGET_RULES:
        _, lo, hi, _, _ = DEFAULT_TARGET_RULES[target_id]
        return [lo, hi]
    default = data.get("default_binder_length_range") or [20, 300]
    return list(default)


DEFAULT_LOCAL_SETTINGS: dict[str, Any] = {
    "compute_hub_url": "http://127.0.0.1:8771",
    "compute_hub_token_file": "",
    "project_id": "protein_design",
    "wiki_vault_dir": "",
    "worker": {
        "max_concurrent": 4,
        "interval_sec": 15.0,
    },
    "memory_jev": {
        "enabled": True,
        "base_url": "",
        "model": "typesafe/jev-preview",
        "env_file": "",
    },
    "director": {
        "enabled": False,
        "cooldown_minutes": 45,
        "max_runs_per_day": 8,
        "min_new_evals": 16,
        "min_idle_gpus": 2,
        "turn_timeout_sec": 480,
        "max_tokens_per_eval": 50000,
        "pi_bin": "pi",
        "model": "",
    },
}


def _validate_http_url(raw: Any, field_name: str, *, allow_empty: bool = False) -> str:
    val = str(raw or "").strip().rstrip("/")
    if not val and allow_empty:
        return ""
    if not (val.startswith("http://") or val.startswith("https://")) or len(val) > 256:
        raise ValueError(f"{field_name} must be a valid http(s):// URL")
    return val


def load_local_settings(project_root: Path | None) -> dict[str, Any]:
    """Load unified local runtime settings from configs/local/settings.yaml with legacy fallback."""
    out: dict[str, Any] = {
        "compute_hub_url": DEFAULT_LOCAL_SETTINGS["compute_hub_url"],
        "compute_hub_token_file": DEFAULT_LOCAL_SETTINGS["compute_hub_token_file"],
        "project_id": DEFAULT_LOCAL_SETTINGS["project_id"],
        "wiki_vault_dir": DEFAULT_LOCAL_SETTINGS["wiki_vault_dir"],
        "worker": dict(DEFAULT_LOCAL_SETTINGS["worker"]),
        "memory_jev": dict(DEFAULT_LOCAL_SETTINGS["memory_jev"]),
        "director": dict(DEFAULT_LOCAL_SETTINGS["director"]),
        "source": "defaults",
    }
    if project_root is None:
        return out

    root = Path(project_root).resolve()
    settings_path = root / "configs/local/settings.yaml"
    legacy_jev = root / "configs/local/memory_jev.yaml"
    legacy_cp = root / "configs/local/compute_providers.yaml"

    # Legacy fallbacks first so settings.yaml always takes highest precedence
    if legacy_cp.is_file():
        try:
            cp_doc = yaml.safe_load(legacy_cp.read_text(encoding="utf-8")) or {}
            for entry in cp_doc.get("providers") or ():
                if isinstance(entry, dict) and str(entry.get("kind") or "").lower() == "compute_hub" and entry.get("enabled", True):
                    if entry.get("url"):
                        out["compute_hub_url"] = str(entry["url"]).strip().rstrip("/")
                    if entry.get("project_id"):
                        out["project_id"] = str(entry["project_id"]).strip()
                    out["source"] = str(legacy_cp)
                    break
        except Exception:
            pass

    if legacy_jev.is_file():
        try:
            j_doc = yaml.safe_load(legacy_jev.read_text(encoding="utf-8")) or {}
            if isinstance(j_doc, dict):
                if "enabled" in j_doc:
                    out["memory_jev"]["enabled"] = bool(j_doc["enabled"])
                for k in ("base_url", "model", "env_file"):
                    if j_doc.get(k) not in (None, ""):
                        out["memory_jev"][k] = str(j_doc[k]).strip()
                out["source"] = str(legacy_jev)
        except Exception:
            pass

    if settings_path.is_file():
        raw = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict):
            if raw.get("compute_hub_url"):
                out["compute_hub_url"] = str(raw["compute_hub_url"]).strip().rstrip("/")
            if raw.get("compute_hub_token_file"):
                out["compute_hub_token_file"] = str(raw["compute_hub_token_file"]).strip()
            if raw.get("project_id"):
                out["project_id"] = str(raw["project_id"]).strip()
            if raw.get("wiki_vault_dir") is not None:
                out["wiki_vault_dir"] = str(raw["wiki_vault_dir"]).strip()
            wk = raw.get("worker")
            if isinstance(wk, dict):
                if wk.get("max_concurrent") is not None:
                    out["worker"]["max_concurrent"] = max(1, min(32, int(wk["max_concurrent"])))
                if wk.get("interval_sec") is not None:
                    out["worker"]["interval_sec"] = max(2.0, min(300.0, float(wk["interval_sec"])))
            mj = raw.get("memory_jev")
            if isinstance(mj, dict):
                if "enabled" in mj:
                    out["memory_jev"]["enabled"] = bool(mj["enabled"])
                for k in ("base_url", "model", "env_file"):
                    if mj.get(k) not in (None, ""):
                        out["memory_jev"][k] = str(mj[k]).strip()
            dr = raw.get("director")
            if isinstance(dr, dict):
                if "enabled" in dr:
                    out["director"]["enabled"] = bool(dr["enabled"])
                if dr.get("cooldown_minutes") is not None:
                    out["director"]["cooldown_minutes"] = max(10, min(720, int(dr["cooldown_minutes"])))
                if dr.get("max_runs_per_day") is not None:
                    out["director"]["max_runs_per_day"] = max(1, min(48, int(dr["max_runs_per_day"])))
                if dr.get("min_new_evals") is not None:
                    out["director"]["min_new_evals"] = max(1, min(500, int(dr["min_new_evals"])))
                if dr.get("min_idle_gpus") is not None:
                    out["director"]["min_idle_gpus"] = max(1, min(32, int(dr["min_idle_gpus"])))
                if dr.get("turn_timeout_sec") is not None:
                    out["director"]["turn_timeout_sec"] = max(60, min(1800, int(dr["turn_timeout_sec"])))
                if dr.get("max_tokens_per_eval") is not None:
                    out["director"]["max_tokens_per_eval"] = max(1000, min(500000, int(dr["max_tokens_per_eval"])))
                for k in ("pi_bin", "model"):
                    if dr.get(k) is not None:
                        out["director"][k] = str(dr[k]).strip()
            out["source"] = str(settings_path)

    return out


def public_local_settings(project_root: Path | None) -> dict[str, Any]:
    """Return strictly non-secret local runtime settings safe to expose to the dashboard UI."""
    s = load_local_settings(project_root)
    return {
        "compute_hub_url": s["compute_hub_url"],
        "worker_max_concurrent": int(s["worker"]["max_concurrent"]),
        "worker_interval_sec": float(s["worker"]["interval_sec"]),
        "jev_enabled": bool(s["memory_jev"]["enabled"]),
        "jev_base_url": str(s["memory_jev"]["base_url"]).rstrip("/"),
        "jev_model": str(s["memory_jev"]["model"]),
        "wiki_vault_dir": str(s.get("wiki_vault_dir") or ""),
        "director_enabled": bool(s["director"]["enabled"]),
        "director_cooldown_minutes": int(s["director"]["cooldown_minutes"]),
        "director_max_runs_per_day": int(s["director"]["max_runs_per_day"]),
        "director_min_new_evals": int(s["director"]["min_new_evals"]),
        "director_turn_timeout_sec": int(s["director"]["turn_timeout_sec"]),
        "director_model": str(s["director"]["model"]),
        "has_env_file": bool(s["memory_jev"].get("env_file")),
        "settings_path": "configs/local/settings.yaml",
    }


def save_local_settings(project_root: Path, patch: dict[str, Any]) -> dict[str, Any]:
    """Validate and atomically save non-secret runtime settings to configs/local/settings.yaml.

    Preserves any private local keys (e.g. env_file, extra_headers) already on disk.
    Never accepts api_key or env_file over the HTTP patch payload.
    """
    if not isinstance(patch, dict):
        raise ValueError("Settings payload must be a JSON object")

    root = Path(project_root).resolve()
    settings_path = root / "configs/local/settings.yaml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)

    current = load_local_settings(root)
    existing_doc: dict[str, Any] = {}
    if settings_path.is_file():
        loaded = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing_doc = loaded

    compute_hub_url = (
        _validate_http_url(patch["compute_hub_url"], "compute_hub_url")
        if "compute_hub_url" in patch
        else current["compute_hub_url"]
    )

    if "worker_max_concurrent" in patch:
        try:
            mc = int(patch["worker_max_concurrent"])
        except (TypeError, ValueError) as exc:
            raise ValueError("worker_max_concurrent must be an integer") from exc
        if not (1 <= mc <= 32):
            raise ValueError("worker_max_concurrent must be between 1 and 32")
    else:
        mc = int(current["worker"]["max_concurrent"])

    if "worker_interval_sec" in patch:
        try:
            iv = float(patch["worker_interval_sec"])
        except (TypeError, ValueError) as exc:
            raise ValueError("worker_interval_sec must be a number") from exc
        if not (2.0 <= iv <= 300.0):
            raise ValueError("worker_interval_sec must be between 2 and 300 seconds")
    else:
        iv = float(current["worker"]["interval_sec"])

    jev_enabled = (
        bool(patch["jev_enabled"])
        if "jev_enabled" in patch
        else bool(current["memory_jev"]["enabled"])
    )
    jev_base_url = (
        _validate_http_url(patch["jev_base_url"], "jev_base_url", allow_empty=True)
        if "jev_base_url" in patch
        else str(current["memory_jev"]["base_url"]).rstrip("/")
    )
    if "jev_model" in patch:
        jev_model = str(patch["jev_model"] or "").strip()
        if not jev_model or len(jev_model) > 120:
            raise ValueError("jev_model must be a non-empty model name (<= 120 chars)")
    else:
        jev_model = str(current["memory_jev"]["model"])

    # Merge strictly whitelisted keys while preserving private fields on disk
    merged_worker = dict(existing_doc.get("worker") or {})
    merged_worker["max_concurrent"] = mc
    merged_worker["interval_sec"] = round(iv, 2)

    merged_jev = dict(existing_doc.get("memory_jev") or {})
    merged_jev["enabled"] = jev_enabled
    merged_jev["base_url"] = jev_base_url
    merged_jev["model"] = jev_model
    if not merged_jev.get("env_file") and current["memory_jev"].get("env_file"):
        merged_jev["env_file"] = current["memory_jev"]["env_file"]

    merged_director = dict(existing_doc.get("director") or {})
    merged_director["enabled"] = (
        bool(patch["director_enabled"])
        if "director_enabled" in patch
        else bool(current["director"]["enabled"])
    )
    if "director_cooldown_minutes" in patch:
        try:
            cd = int(patch["director_cooldown_minutes"])
        except (TypeError, ValueError) as exc:
            raise ValueError("director_cooldown_minutes must be an integer") from exc
        if not (10 <= cd <= 720):
            raise ValueError("director_cooldown_minutes must be between 10 and 720")
        merged_director["cooldown_minutes"] = cd
    else:
        merged_director.setdefault("cooldown_minutes", int(current["director"]["cooldown_minutes"]))

    if "director_max_runs_per_day" in patch:
        try:
            mr = int(patch["director_max_runs_per_day"])
        except (TypeError, ValueError) as exc:
            raise ValueError("director_max_runs_per_day must be an integer") from exc
        if not (1 <= mr <= 48):
            raise ValueError("director_max_runs_per_day must be between 1 and 48")
        merged_director["max_runs_per_day"] = mr
    else:
        merged_director.setdefault("max_runs_per_day", int(current["director"]["max_runs_per_day"]))

    if "director_min_new_evals" in patch:
        try:
            me = int(patch["director_min_new_evals"])
        except (TypeError, ValueError) as exc:
            raise ValueError("director_min_new_evals must be an integer") from exc
        if not (1 <= me <= 500):
            raise ValueError("director_min_new_evals must be between 1 and 500")
        merged_director["min_new_evals"] = me
    else:
        merged_director.setdefault("min_new_evals", int(current["director"]["min_new_evals"]))

    if "director_turn_timeout_sec" in patch:
        try:
            tt = int(patch["director_turn_timeout_sec"])
        except (TypeError, ValueError) as exc:
            raise ValueError("director_turn_timeout_sec must be an integer") from exc
        if not (60 <= tt <= 1800):
            raise ValueError("director_turn_timeout_sec must be between 60 and 1800")
        merged_director["turn_timeout_sec"] = tt
    else:
        merged_director.setdefault("turn_timeout_sec", int(current["director"]["turn_timeout_sec"]))

    if "director_model" in patch:
        dm = str(patch["director_model"] or "").strip()
        if len(dm) > 120:
            raise ValueError("director_model must be <= 120 chars")
        merged_director["model"] = dm
    else:
        merged_director.setdefault("model", str(current["director"]["model"]))

    out_doc = dict(existing_doc)
    out_doc["compute_hub_url"] = compute_hub_url
    out_doc.setdefault("project_id", current["project_id"])
    if "wiki_vault_dir" in patch:
        vdir = str(patch["wiki_vault_dir"] or "").strip()
        if len(vdir) > 300:
            raise ValueError("wiki_vault_dir path is too long")
        out_doc["wiki_vault_dir"] = vdir
    out_doc["worker"] = merged_worker
    out_doc["memory_jev"] = merged_jev
    out_doc["director"] = merged_director

    header = (
        "# Git-ignored local runtime settings for Protein Studio vNext.\n"
        "# Main agent model selection & gateway rate limiting are managed externally by your LLM gateway + native pi.\n"
    )
    body = header + yaml.safe_dump(out_doc, sort_keys=False, allow_unicode=True)
    tmp = settings_path.with_suffix(".yaml.tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(settings_path)
    return public_local_settings(root)

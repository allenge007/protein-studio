"""Stdlib-only JEV / Decisions API client for SAG2 recall and Horon sensor judgment."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.request

import yaml


class JevUnavailableError(RuntimeError):
    """Raised when the JEV Decisions gateway is unconfigured, unreachable, or errors."""


@dataclass
class JevConfig:
    enabled: bool = True
    base_url: str = ""
    model: str = "typesafe/jev-preview"
    protocol: str = "auto"
    api_key: str = ""
    extra_headers: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 15.0
    max_hop1_candidates: int = 40
    max_hop2_candidates: int = 12
    hop2_seed_threshold: float = 0.50
    source: str = "defaults"


def _parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def load_jev_config(project_root: Path | None = None, *, config_path: Path | None = None) -> JevConfig:
    """Load JEV Decisions API config from env vars, configs/local/settings.yaml, or legacy memory_jev.yaml."""
    yaml_doc: dict[str, Any] = {}
    src_label = "env/defaults"
    if config_path is not None:
        if config_path.is_file():
            yaml_doc = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            src_label = str(config_path)
    elif project_root is not None:
        root = Path(project_root).resolve()
        unified = root / "configs/local/settings.yaml"
        legacy = root / "configs/local/memory_jev.yaml"
        if legacy.is_file():
            raw_leg = yaml.safe_load(legacy.read_text(encoding="utf-8")) or {}
            if isinstance(raw_leg, dict):
                yaml_doc.update(raw_leg)
                src_label = str(legacy)
        if unified.is_file():
            raw_uni = yaml.safe_load(unified.read_text(encoding="utf-8")) or {}
            if isinstance(raw_uni, dict) and isinstance(raw_uni.get("memory_jev"), dict):
                yaml_doc.update(raw_uni["memory_jev"])
                src_label = str(unified)

    env_vals: dict[str, str] = {}
    env_file_raw = str(yaml_doc.get("env_file") or os.environ.get("INFRA_DECISIONS_ENV") or "").strip()
    if env_file_raw:
        ep = Path(env_file_raw).expanduser()
        if ep.is_file():
            env_vals = _parse_dotenv(ep)
            src_label = f"{src_label} -> {ep.name}"

    def _get(env_key: str, yaml_key: str, default: str = "") -> str:
        if env_key in os.environ and os.environ[env_key] != "":
            return os.environ[env_key].strip()
        if yaml_key in yaml_doc and yaml_doc[yaml_key] not in (None, ""):
            return str(yaml_doc[yaml_key]).strip()
        if env_key in env_vals and env_vals[env_key] != "":
            return env_vals[env_key].strip()
        return default

    extra_raw = _get("DECISIONS_EXTRA_HEADERS_JSON", "extra_headers_json", "{}")
    extra_headers: dict[str, str] = {}
    if isinstance(yaml_doc.get("extra_headers"), dict):
        extra_headers.update({str(k): str(v) for k, v in yaml_doc["extra_headers"].items()})
    if extra_raw:
        try:
            parsed = json.loads(extra_raw)
            if isinstance(parsed, dict):
                extra_headers.update({str(k): str(v) for k, v in parsed.items()})
        except json.JSONDecodeError:
            pass

    return JevConfig(
        enabled=bool(yaml_doc.get("enabled", True)),
        base_url=_get("DECISIONS_BASE_URL", "base_url", "").rstrip("/"),
        model=_get("DECISIONS_MODEL", "model", "typesafe/jev-preview"),
        protocol=_get("DECISIONS_PROTOCOL", "protocol", "auto").lower() or "auto",
        api_key=_get("DECISIONS_API_KEY", "api_key", ""),
        extra_headers=extra_headers,
        timeout_sec=float(yaml_doc.get("timeout_sec") or 15.0),
        max_hop1_candidates=int(yaml_doc.get("max_hop1_candidates") or 40),
        max_hop2_candidates=int(yaml_doc.get("max_hop2_candidates") or 12),
        hop2_seed_threshold=float(yaml_doc.get("hop2_seed_threshold") or 0.50),
        source=src_label,
    )


def infer_protocol(cfg: JevConfig) -> str:
    if cfg.protocol in {"decisions", "gemini", "openai_chat"}:
        return cfg.protocol
    m = cfg.model.lower()
    if "gemini-decision" in m or m.startswith("google/models/gemini"):
        return "gemini"
    return "decisions"


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise JevUnavailableError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except Exception as exc:
        raise JevUnavailableError(f"Request failed for {url}: {exc}") from exc


def _build_headers(cfg: JevConfig) -> dict[str, str]:
    headers = dict(cfg.extra_headers)
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    return headers


def _extract_scores_map(resp: dict[str, Any], candidates: list[dict[str, str]]) -> dict[str, float]:
    decisions = resp.get("answers") or resp.get("decisions") or resp.get("results") or []
    scores: dict[str, float] = {}
    if isinstance(decisions, list):
        for idx, item in enumerate(decisions):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("name") or item.get("id") or (candidates[idx]["id"] if idx < len(candidates) else f"c_{idx}"))
            val = item.get("probability", item.get("score", item.get("confidence")))
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores[cid] = max(0.0, min(1.0, float(val)))
            elif str(item.get("choice", "")).lower() in {"yes", "true", "1"}:
                scores[cid] = 1.0
            elif str(item.get("choice", "")).lower() in {"no", "false", "0"}:
                scores[cid] = 0.0
    return scores


def score_candidates(
    query: str,
    candidates: list[dict[str, str]],
    cfg: JevConfig,
    *,
    timeout: float | None = None,
) -> list[dict[str, Any]]:
    """Score candidate memory blurbs via JEV Decisions API (decisions / gemini / openai_chat)."""
    if not candidates:
        return []
    if not cfg.enabled:
        raise JevUnavailableError("JEV is disabled in config")
    base = cfg.base_url.rstrip("/")
    if not base:
        raise JevUnavailableError("JEV base_url is not configured")
    t_sec = float(timeout if timeout is not None else cfg.timeout_sec)
    proto = infer_protocol(cfg)
    headers = _build_headers(cfg)

    if proto == "openai_chat":
        items_txt = "\n".join(f"- id={c['id']} | title={c.get('title', c['id'])} | hint={c.get('text', '')}" for c in candidates)
        payload = {
            "model": cfg.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "Return ONLY a JSON object mapping each candidate id to a relevance probability in [0.0, 1.0].",
                },
                {"role": "user", "content": f"Query: {query}\n\nCandidates:\n{items_txt}"},
            ],
        }
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        resp = _post_json(url, payload, headers, t_sec)
        txt = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            raise JevUnavailableError(f"Malformed chat scoring response from {url}")
        raw_map = json.loads(m.group(0))
        scores = {str(k): max(0.0, min(1.0, float(v))) for k, v in raw_map.items() if isinstance(v, (int, float))}
    else:
        if proto == "gemini" and "127.0.0.1" not in base and "localhost" not in base:
            questions = [
                {
                    "id": str(c["id"]),
                    "type": "noul",
                    "prompt": (
                        f"Should memory '{c.get('title') or c['id']}' be recalled for this query/context?\n"
                        f"Context hint: {c.get('text') or '(none)'}"
                    ),
                }
                for c in candidates
            ]
            payload = {
                "model": cfg.model,
                "input": {"text": query},
                "questions": questions,
            }
            model_path = cfg.model if cfg.model.startswith("models/") else f"models/{cfg.model.removeprefix('google/models/')}"
            url = f"{base}/{model_path}:decide"
            if cfg.api_key and "x-goog-api-key" not in {k.lower() for k in headers}:
                headers["x-goog-api-key"] = cfg.api_key
        else:
            questions = [
                {
                    "name": str(c["id"]),
                    "type": "predicate",
                    "instructions": (
                        f"Should memory '{c.get('title') or c['id']}' be recalled for this query/context?\n"
                        f"Context hint: {c.get('text') or '(none)'}"
                    ),
                }
                for c in candidates
            ]
            payload = {
                "model": cfg.model,
                "input": query,
                "questions": questions,
            }
            url = base if base.endswith(("/decisions", "/decide", "/systemone")) else f"{base}/decisions"
        resp = _post_json(url, payload, headers, t_sec)
        scores = _extract_scores_map(resp, candidates)
        if not scores:
            raise JevUnavailableError(f"Malformed decisions response from {url}")

    ranked = [{"id": str(c["id"]), "score": round(float(scores.get(str(c["id"]), 0.0)), 4)} for c in candidates]
    ranked.sort(key=lambda x: -x["score"])
    return ranked


def ask_yes_no(state_text: str, question: str, cfg: JevConfig, *, timeout: float | None = None) -> float:
    """Evaluate a single yes/no judgment via JEV Decisions API (for Horon sensor_hooks)."""
    ranked = score_candidates(
        state_text,
        [{"id": "q0", "title": "sensor_check", "text": question}],
        cfg,
        timeout=timeout,
    )
    return float(ranked[0]["score"]) if ranked else 0.0

"""Pure-Python worker runner configs, shard-group helpers, latency estimation, and 5-seed promotion selection."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Protocol
import uuid

from src.core.store import OFFICIAL_SEEDS, FlywheelStore
from src.worker.engine_registry import is_eval_job_kind

_TERMINAL_GEN_STAGES = {"PROTEINMPNN_DESIGN", "BINDCRAFT2_GEN", "PPIFLOW_GEN"}


def _job_attempt_matches(
    cur_row: dict[str, Any] | None,
    expected_job: dict[str, Any],
    *,
    expected_status: str | None = "RUNNING",
) -> bool:
    """Compare active attempt identity + status before mutating a RUNNING job."""
    if not cur_row:
        return False
    if expected_status is not None:
        if str(cur_row.get("status") or "").upper() != expected_status.upper():
            return False
    try:
        cur_p = json.loads(cur_row.get("payload_json") or "{}")
        exp_p = json.loads(expected_job.get("payload_json") or "{}")
    except Exception:
        return False
    if not isinstance(cur_p, dict) or not isinstance(exp_p, dict):
        return False
    if int(cur_p.get("retry_count") or 0) != int(exp_p.get("retry_count") or 0):
        return False
    if int(cur_p.get("dispatch_attempt") or 0) != int(exp_p.get("dispatch_attempt") or 0):
        return False
    if cur_row.get("pid") != expected_job.get("pid"):
        return False
    if cur_row.get("remote_workdir") != expected_job.get("remote_workdir"):
        return False
    if cur_p.get("hub_job_id") != exp_p.get("hub_job_id"):
        return False
    if cur_row.get("started_at") != expected_job.get("started_at"):
        return False
    return True


def _validate_cleanup_job_doc(job_doc: Any) -> bool:
    if not isinstance(job_doc, dict) or not str(job_doc.get("job_id") or "").strip():
        return False
    if "payload_json" not in job_doc:
        return False
    pj = job_doc.get("payload_json")
    try:
        parsed = json.loads(str(pj or "{}")) if isinstance(pj, str) else pj
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    has_hub = bool(str(parsed.get("hub_job_id") or "").strip())
    has_ssh = bool(str(job_doc.get("host") or "").strip()) and bool(str(job_doc.get("remote_workdir") or "").strip())
    is_local_only = job_doc.get("local_only") is True
    return bool(has_hub or has_ssh or is_local_only)


def _build_cleanup_snapshot(
    job: dict[str, Any], payload_override: dict[str, Any] | None = None
) -> dict[str, Any]:
    if payload_override is not None:
        pdoc = dict(payload_override)
    else:
        try:
            raw_p = json.loads(job.get("payload_json") or "{}")
            pdoc = dict(raw_p) if isinstance(raw_p, dict) else {}
        except Exception:
            pdoc = {}
    pdoc.pop("_dispatch_claim", None)
    has_hub = bool(str(pdoc.get("hub_job_id") or "").strip())
    has_ssh = bool(str(job.get("host") or "").strip()) and bool(str(job.get("remote_workdir") or "").strip())
    return {
        "job_id": str(job["job_id"]),
        "arm_id": job.get("arm_id"),
        "target_id": job.get("target_id"),
        "host": job.get("host"),
        "gpu_index": job.get("gpu_index"),
        "remote_workdir": job.get("remote_workdir"),
        "payload_json": json.dumps(pdoc, ensure_ascii=False),
        "local_only": not (has_hub or has_ssh),
    }


def _is_job_settlement_superseded(
    cur_row: dict[str, Any] | None,
    expected_job: dict[str, Any],
    expected_payload: dict[str, Any],
) -> bool:
    """Return True if a concurrent retry/requeue/dispatch invalidated this attempt snapshot."""
    if not cur_row:
        return True
    cur_st = str(cur_row.get("status") or "").upper()
    exp_st = str(expected_job.get("status") or "").upper()
    if cur_st in {"SUCCEEDED", "RECOVERED"}:
        return False
    if cur_st != exp_st:
        if exp_st == "RUNNING":
            return True
        if exp_st == "QUEUED" and cur_st in {"FAILED", "CANCELLED"}:
            return True
    if exp_st == "RUNNING":
        return not _job_attempt_matches(cur_row, expected_job, expected_status="RUNNING")
    try:
        cur_p = json.loads(cur_row.get("payload_json") or "{}")
    except Exception:
        return True
    if not isinstance(cur_p, dict):
        return True
    if int(cur_p.get("retry_count") or 0) != int(expected_payload.get("retry_count") or 0):
        return True
    if int(cur_p.get("dispatch_attempt") or 0) != int(expected_payload.get("dispatch_attempt") or 0):
        return True
    if (
        bool(cur_row.get("remote_workdir"))
        and bool(expected_job.get("remote_workdir"))
        and cur_row.get("remote_workdir") != expected_job.get("remote_workdir")
    ):
        return True
    return False


def _parse_iso_epoch(raw: Any) -> float | None:
    s = str(raw or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _parse_recipe(arm: dict[str, Any] | None) -> dict[str, Any]:
    if not arm:
        return {}
    try:
        obj = json.loads(arm.get("recipe_json") or "{}")
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _arm_allows_new_generation(arm: dict[str, Any] | None) -> bool:
    """Return True iff the arm is ACTIVE and not explicitly halted from starting new gen rounds."""
    if not arm:
        return False
    if str(arm.get("status") or "").upper() != "ACTIVE":
        return False
    recipe = _parse_recipe(arm)
    if recipe.get("generation_halted"):
        return False
    max_rounds = recipe.get("max_rounds")
    if max_rounds is not None and int(arm.get("round_idx") or 0) >= int(max_rounds):
        return False
    return True


def _arm_allows_dispatch(arm: dict[str, Any] | None, kind: str) -> bool:
    """Allow draining queued eval jobs even on generation_halted/CONVERGED arms, but block gen jobs."""
    if not arm:
        return False
    status = str(arm.get("status") or "").upper()
    recipe = _parse_recipe(arm)
    if is_eval_job_kind(kind):
        # Allow draining evaluation jobs unless the arm is explicitly PAUSED/RETIRED
        return status not in {"PAUSED", "RETIRED"}
    if status != "ACTIVE":
        return False
    return not bool(recipe.get("generation_halted"))


class ComputeBackend(Protocol):
    def probe_gpus(self) -> list[dict[str, Any]]: ...
    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]: ...
    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]: ...
    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]: ...
    def cleanup_remote(self, job: dict[str, Any]) -> None: ...


class WorkGenerator(Protocol):
    def produce_next_batch(self, arm: dict[str, Any], store: FlywheelStore) -> dict[str, Any] | None: ...


@dataclass
class RunnerConfig:
    root_dir: Path
    max_concurrent: int = 4
    soft_disk_gb: float = 10.0
    hard_disk_gb: float = 20.0
    noise_band: float = 0.008
    min_ipsae_keep: float = 0.45
    top_k_keep: int = 50
    promote_top_k_5seed: int = 4
    promote_min_ipsae: float = 0.55
    recompute_delta_max: float = 1e-5
    max_concurrent_slow_target: int = 2
    slow_target_eval_sec_threshold: float = 1800.0


def _score_promotion_candidates(
    store: FlywheelStore,
    arm_id: str,
    top_k: int,
    *,
    min_ipsae: float = 0.0,
) -> list[dict[str, Any]]:
    """Select unique sequences on this arm that hit >= min_ipsae and still lack seeds in 42..46.

    Deduplicates across candidate aliases sharing (target_id, seq_sha256), excludes seeds
    already evaluated on ANY alias or currently claimed in QUEUED/RUNNING eval jobs, and
    enforces per-cluster diversity quota before overflow.
    """
    arm_rows = store.query_all("SELECT target_id FROM arms WHERE arm_id=?", (arm_id,))
    if not arm_rows:
        return []
    target_id = str(arm_rows[0]["target_id"])

    # Gather all scored candidate rows belonging to this arm
    arm_scored = store.query_all(
        """
        SELECT c.candidate_id, c.target_id, c.seq_sha256, c.sequence, c.cluster_id,
               c.parent_backbone_id, c.cif_relpath,
               MAX(p.ipsae_min) AS best_ipsae,
               AVG(p.plddt_binder) AS avg_plddt
        FROM candidates c
        JOIN predictions p ON c.candidate_id = p.candidate_id
        WHERE c.arm_id=? AND c.t0_pass=1 AND p.ipsae_min IS NOT NULL
        GROUP BY c.candidate_id
        ORDER BY best_ipsae DESC, c.candidate_id ASC
        """,
        (arm_id,),
    )
    if not arm_scored:
        return []

    # Map seq_sha256 -> distinct official seeds already evaluated across ANY alias on this target
    target_shas = sorted({str(r["seq_sha256"]) for r in arm_scored})
    placeholders = ",".join("?" for _ in target_shas)
    done_seed_rows = store.query_all(
        f"""
        SELECT c.seq_sha256, p.seed
        FROM candidates c
        JOIN predictions p ON c.candidate_id = p.candidate_id
        WHERE c.target_id=? AND c.seq_sha256 IN ({placeholders}) AND p.ipsae_min IS NOT NULL
        """,
        (target_id, *target_shas),
    )
    done_seeds_by_sha: dict[str, set[int]] = {}
    for dr in done_seed_rows:
        s = int(dr["seed"])
        if s in OFFICIAL_SEEDS:
            done_seeds_by_sha.setdefault(str(dr["seq_sha256"]), set()).add(s)

    # Map candidate_id -> seq_sha256 for this target so we can exclude seeds already in flight
    cid_to_sha = {
        str(r["candidate_id"]): str(r["seq_sha256"])
        for r in store.query_all(
            f"SELECT candidate_id, seq_sha256 FROM candidates WHERE target_id=? AND seq_sha256 IN ({placeholders})",
            (target_id, *target_shas),
        )
    }
    inflight_seeds_by_sha: dict[str, set[int]] = {}
    for j in store.query_all(
        "SELECT payload_json FROM gpu_jobs WHERE target_id=? AND status IN ('QUEUED','DISPATCHING','RUNNING')",
        (target_id,),
    ):
        try:
            jp = json.loads(j.get("payload_json") or "{}")
        except json.JSONDecodeError:
            continue
        if not is_eval_job_kind(jp.get("kind")):
            continue
        jseeds = {int(s) for s in (jp.get("seeds") or []) if int(s) in OFFICIAL_SEEDS}
        if not jseeds:
            continue
        for item in (jp.get("candidates") or []):
            cid = str(item["candidate_id"]) if isinstance(item, dict) else str(item)
            sha = cid_to_sha.get(cid)
            if sha:
                inflight_seeds_by_sha.setdefault(sha, set()).update(jseeds)

    # Collapse arm candidates by unique seq_sha256, choosing strongest representative
    unique_cands: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    for r in arm_scored:
        sha = str(r["seq_sha256"])
        if sha in seen_shas:
            continue
        seen_shas.add(sha)
        best_v = float(r["best_ipsae"] or 0.0)
        if best_v <= 0.0 or best_v < float(min_ipsae):
            continue
        done_s = done_seeds_by_sha.get(sha, set())
        inflight_s = inflight_seeds_by_sha.get(sha, set())
        missing = [s for s in OFFICIAL_SEEDS if s not in done_s and s not in inflight_s]
        if not missing:
            continue
        rec = dict(r)
        rec["n_seeds"] = len(done_s)
        rec["missing_seeds"] = missing
        unique_cands.append(rec)

    # Pass 1: at most 1 sequence per cluster_id; Pass 2: overflow if top_k still has room
    need_multi: list[dict[str, Any]] = []
    overflow: list[dict[str, Any]] = []
    seen_clusters: set[str] = set()
    for r in unique_cands:
        cl = str(r.get("cluster_id") or r.get("parent_backbone_id") or r["seq_sha256"])
        if cl in seen_clusters:
            overflow.append(r)
            continue
        seen_clusters.add(cl)
        need_multi.append(r)
        if len(need_multi) >= top_k:
            break
    if len(need_multi) < top_k:
        for r in overflow:
            need_multi.append(r)
            if len(need_multi) >= top_k:
                break
    return need_multi


def estimate_target_inference_sec(
    store: FlywheelStore,
    target_id: str,
    vram_gb: float = 18.0,
) -> float:
    """Estimate per-prediction ESMFold2 inference wall time (sec) using empirical median with VRAM fallback."""
    rows = store.query_all(
        """
        SELECT p.inference_sec FROM predictions p
        JOIN candidates c ON p.candidate_id = c.candidate_id
        WHERE c.target_id=? AND p.inference_sec IS NOT NULL AND p.inference_sec > 5.0
        ORDER BY p.created_at DESC
        LIMIT 20
        """,
        (target_id,),
    )
    vals = sorted(float(r["inference_sec"]) for r in rows)
    if len(vals) >= 2:
        return vals[len(vals) // 2]
    if str(target_id).upper() == "TFR1" or float(vram_gb) >= 21.5:
        return 3600.0
    if float(vram_gb) >= 19.0:
        return 480.0
    return 300.0


def shard_eval_job_spec(
    spec: dict[str, Any],
    *,
    target_id: str,
    vram_gb: float = 18.0,
    avg_inference_sec: float | None = None,
    target_shard_minutes: float = 25.0,
) -> list[dict[str, Any]]:
    """Split large ESMFold2 / 5-seed batches into runtime-calibrated parallel GPU shards."""
    kind = str(spec.get("kind") or "")
    if not is_eval_job_kind(kind):
        return [spec]

    cands = list(spec.get("candidates") or [])
    seeds = [int(s) for s in (spec.get("seeds") or [42])]
    if not cands or not seeds:
        return [spec]

    if avg_inference_sec is not None and float(avg_inference_sec) > 0.0:
        eff_sec = float(avg_inference_sec)
    elif str(target_id).upper() == "TFR1" or float(vram_gb) >= 21.5:
        eff_sec = 3600.0
    elif float(vram_gb) >= 19.0:
        eff_sec = 480.0
    else:
        eff_sec = 300.0

    target_sec = max(300.0, float(target_shard_minutes) * 60.0)
    max_preds = max(1, min(12, int(round(target_sec / max(30.0, eff_sec)))))
    if str(target_id).upper() == "TFR1" or float(vram_gb) >= 21.5:
        max_preds = min(max_preds, 2)

    total_preds = len(cands) * len(seeds)
    if total_preds <= max_preds:
        return [spec]

    chunks: list[tuple[list[Any], list[int]]] = []
    if len(seeds) <= max_preds:
        c_per_shard = max(1, max_preds // len(seeds))
        for i in range(0, len(cands), c_per_shard):
            chunks.append((cands[i : i + c_per_shard], seeds))
    else:
        for cand in cands:
            for j in range(0, len(seeds), max_preds):
                chunks.append(([cand], seeds[j : j + max_preds]))

    if len(chunks) <= 1:
        return [spec]

    group_id = f"sh-{uuid.uuid4().hex[:8]}"
    total_shards = len(chunks)
    out: list[dict[str, Any]] = []
    for idx, (c_chunk, s_chunk) in enumerate(chunks):
        sh = dict(spec)
        sh.pop("job_id", None)
        sh["candidates"] = c_chunk
        if "candidate_ids" in sh:
            sh["candidate_ids"] = [
                (c["candidate_id"] if isinstance(c, dict) else str(c)) for c in c_chunk
            ]
        sh["seeds"] = list(s_chunk)
        sh["n_preds"] = len(c_chunk) * len(s_chunk)
        sh["shard_group_id"] = group_id
        sh["shard_index"] = idx
        sh["shard_total"] = total_shards
        out.append(sh)
    return out


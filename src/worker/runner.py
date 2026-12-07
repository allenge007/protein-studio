"""Never-blocking pure-Python flywheel runner (zero LLM calls on the hot path)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Protocol
import uuid

from src.science.generators.local_cdr_evolve import advance_evolution_round
from src.science.scoring.diagnostics import classify_failure_signature, independent_recompute_ipsae_min
from src.core.gc import enforce_disk_quota, settle_batch_artifacts
from src.core.store import FLOOR_MIN_SEEDS, OFFICIAL_SEEDS, FlywheelStore, utc_now
from src.worker.engine_registry import GEN_JOB_KINDS, is_eval_job_kind


_TERMINAL_GEN_STAGES = {"PROTEINMPNN_DESIGN", "BINDCRAFT2_GEN", "PPIFLOW_GEN"}
_SETTLE_LOCKS_GUARD = threading.Lock()
_SETTLE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_DISPATCH_LOCKS_GUARD = threading.Lock()
_DISPATCH_LOCKS: dict[tuple[str, str], threading.Lock] = {}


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


class FlywheelRunner:
    """Deterministic control loop: continues executing and refilling queues even with LLMs offline."""

    def __init__(
        self,
        store: FlywheelStore,
        backend: ComputeBackend,
        generator: WorkGenerator | None = None,
        config: RunnerConfig | None = None,
    ):
        self.store = store
        self.backend = backend
        self.generator = generator
        self.config = config or RunnerConfig(root_dir=store.db_path.parent)
        self.assets_root = self.config.root_dir / "assets"
        self.scratch_root = self.config.root_dir / "scratch"

    def _db_lock_key(self) -> str:
        raw_path = str(self.store.db_path)
        return f":memory:{id(self.store)}" if raw_path == ":memory:" else str(self.store.db_path.resolve())

    @contextmanager
    def _job_settle_lock(self, job_id: str):
        raw_path = str(self.store.db_path)
        db_key = self._db_lock_key()
        with _SETTLE_LOCKS_GUARD:
            lk = _SETTLE_LOCKS.get((db_key, job_id))
            if lk is None:
                lk = threading.Lock()
                _SETTLE_LOCKS[(db_key, job_id)] = lk
        with lk:
            fh = None
            try:
                if raw_path != ":memory:":
                    lock_dir = self.store.db_path.parent / ".locks"
                    lock_dir.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:24]
                    fh = (lock_dir / f"settle_{digest}.lock").open("a+", encoding="utf-8")
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if fh is not None:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    finally:
                        fh.close()

    @contextmanager
    def _job_dispatch_lock(self, job_id: str, *, blocking: bool = True):
        raw_path = str(self.store.db_path)
        db_key = self._db_lock_key()
        with _DISPATCH_LOCKS_GUARD:
            lk = _DISPATCH_LOCKS.get((db_key, job_id))
            if lk is None:
                lk = threading.Lock()
                _DISPATCH_LOCKS[(db_key, job_id)] = lk
        if not lk.acquire(blocking=blocking):
            yield False
            return
        fh = None
        try:
            if raw_path != ":memory:":
                lock_dir = self.store.db_path.parent / ".locks"
                lock_dir.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:24]
                fh = (lock_dir / f"dispatch_{digest}.lock").open("a+", encoding="utf-8")
                try:
                    fcntl.flock(
                        fh.fileno(),
                        fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB),
                    )
                except OSError:
                    fh.close()
                    fh = None
                    yield False
                    return
            yield True
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                finally:
                    fh.close()
            lk.release()

    def _purge_scratch_and_ack_remote(
        self,
        job: dict[str, Any],
        scratch: Path | None,
        tar_path: Path | None = None,
        *,
        cleanup_key: str | None = None,
        cleanup_token: str | None = None,
    ) -> int:
        if not _validate_cleanup_job_doc(job):
            return 0
        purged = 0
        local_ok = True
        if tar_path is not None and tar_path.is_file():
            try:
                purged += tar_path.stat().st_size
                tar_path.unlink(missing_ok=True)
            except OSError:
                local_ok = False
        if scratch is not None and scratch.exists():
            for p in scratch.rglob("*"):
                if p.is_file():
                    try:
                        purged += p.stat().st_size
                    except OSError:
                        pass
            try:
                shutil.rmtree(scratch)
            except OSError:
                local_ok = False
        if (tar_path is not None and tar_path.exists()) or (scratch is not None and scratch.exists()):
            local_ok = False
        remote_ok = True
        try:
            self.backend.cleanup_remote(job)
        except Exception:
            remote_ok = False
        if local_ok and remote_ok:
            self.store.mark_pending_job_cleanup_done(
                str(cleanup_key or job["job_id"]),
                cleanup_token=cleanup_token,
            )
        return purged

    def _drain_pending_job_cleanups(self) -> int:
        cleared = 0
        for row in self.store.list_pending_job_cleanups():
            ckey = str(row["job_id"])
            ctok = str(row["cleanup_token"]) if row.get("cleanup_token") is not None else None
            scratch = Path(str(row["scratch_dir"])) if row.get("scratch_dir") else None
            tar_raw = row.get("tar_path")
            tar_p = Path(str(tar_raw)) if tar_raw else None
            snap_raw = row.get("job_snapshot_json")
            if snap_raw is not None:
                try:
                    job_doc = json.loads(str(snap_raw))
                except Exception:
                    continue
                if not _validate_cleanup_job_doc(job_doc):
                    continue
            else:
                # Fail closed on orphaned or still-active legacy rows
                row_status = str(row.get("status") or "").upper()
                if row_status not in {"SUCCEEDED", "RECOVERED", "FAILED", "CANCELLED"}:
                    continue
                try:
                    raw_pj = json.loads(row.get("payload_json") or "{}")
                except Exception:
                    continue
                if not isinstance(raw_pj, dict):
                    continue
                has_hub = bool(str(raw_pj.get("hub_job_id") or "").strip())
                has_ssh = bool(str(row.get("host") or "").strip()) and bool(str(row.get("remote_workdir") or "").strip())
                job_doc = {
                    "job_id": ckey,
                    "arm_id": row.get("arm_id"),
                    "target_id": row.get("target_id"),
                    "host": row.get("host"),
                    "gpu_index": row.get("gpu_index"),
                    "remote_workdir": row.get("remote_workdir"),
                    "payload_json": row.get("payload_json") or "{}",
                    "local_only": not (has_hub or has_ssh),
                }
                if not _validate_cleanup_job_doc(job_doc):
                    continue
            self._purge_scratch_and_ack_remote(
                job_doc, scratch, tar_p, cleanup_key=ckey, cleanup_token=ctok
            )
            still_matching = (
                self.store.query_all(
                    "SELECT 1 FROM pending_job_cleanups WHERE job_id=? AND cleanup_token=?",
                    (ckey, ctok),
                )
                if ctok is not None
                else self.store.query_all(
                    "SELECT 1 FROM pending_job_cleanups WHERE job_id=? AND cleanup_token IS NULL",
                    (ckey,),
                )
            )
            if not still_matching:
                cleared += 1
        return cleared

    def reconcile_on_startup(self) -> dict[str, Any]:
        """Re-attach RUNNING jobs after crash/restart by PID + artifact count (immune to clock skew)."""
        dispatching_rows = self.store.query_all("SELECT job_id FROM gpu_jobs WHERE status='DISPATCHING'")
        for dr in dispatching_rows:
            djid = str(dr["job_id"])
            with self._job_dispatch_lock(djid, blocking=False) as got_lock:
                if not got_lock:
                    continue
                cur_list = self.store.query_all("SELECT * FROM gpu_jobs WHERE job_id=?", (djid,))
                if not cur_list:
                    continue
                cur_row_d = cur_list[0]
                if str(cur_row_d.get("status") or "").upper() != "DISPATCHING":
                    continue
                try:
                    dp = json.loads(cur_row_d.get("payload_json") or "{}")
                    if not isinstance(dp, dict):
                        dp = {}
                except Exception:
                    dp = {}
                claim_tok = dp.get("_dispatch_claim") if isinstance(dp.get("_dispatch_claim"), str) else None
                if dp.get("pending_dispatch_key") and hasattr(self.backend, "recover_pending_dispatch"):
                    try:
                        rec = self.backend.recover_pending_dispatch(cur_row_d)
                    except Exception:
                        rec = None
                    if rec is not None and rec.get("status") == "RUNNING":
                        if "host" in rec:
                            rhost = str(rec["host"]) if rec.get("host") is not None else None
                            rgidx = (
                                int(rec["gpu_index"])
                                if (rhost is not None and rec.get("gpu_index") is not None)
                                else None
                            )
                        else:
                            rhost, rgidx = cur_row_d.get("host"), cur_row_d.get("gpu_index")
                        upd_r: dict[str, Any] = {
                            "status": "RUNNING",
                            "host": rhost,
                            "gpu_index": rgidx,
                            "pid": rec.get("pid"),
                            "remote_workdir": rec.get("remote_workdir"),
                            "started_at": cur_row_d.get("started_at") or utc_now(),
                        }
                        if rec.get("payload_json") is not None:
                            upd_r["payload_json"] = rec["payload_json"]
                        with self.store.transaction() as db:
                            if claim_tok:
                                self.store.finalize_dispatch_claim_locked(db, djid, claim_tok, **upd_r)
                            else:
                                self.store.update_job_locked(db, djid, **upd_r)
                        continue
                    if rec is not None and rec.get("status") == "FAILED":
                        fail_r: dict[str, Any] = {
                            "status": "FAILED",
                            "error_summary": rec.get("error") or "DISPATCH_FAILED",
                            "finished_at": utc_now(),
                        }
                        if rec.get("remote_workdir") is not None:
                            fail_r["remote_workdir"] = rec["remote_workdir"]
                        if "host" in rec:
                            fhost = str(rec["host"]) if rec.get("host") is not None else None
                            fgidx = (
                                int(rec["gpu_index"])
                                if (fhost is not None and rec.get("gpu_index") is not None)
                                else None
                            )
                            fail_r["host"] = fhost
                            fail_r["gpu_index"] = fgidx
                        if rec.get("payload_json") is not None:
                            fail_r["payload_json"] = rec["payload_json"]
                        self._update_job_and_finalize_shard_atomic(
                            cur_row_d,
                            dp,
                            job_fields=fail_r,
                            cached_success=False,
                            expected_dispatch_claim=claim_tok,
                        )
                        continue
                with self.store.transaction() as db:
                    cur = db.execute(
                        "SELECT status, payload_json FROM gpu_jobs WHERE job_id=?",
                        (djid,),
                    ).fetchone()
                    if cur is None or str(cur["status"] or "").upper() != "DISPATCHING":
                        continue
                    try:
                        dp2 = json.loads(cur["payload_json"] or "{}")
                        if isinstance(dp2, dict):
                            dp2.pop("_dispatch_claim", None)
                            dp2.pop("_dispatch_key_fresh", None)
                            pj_str = json.dumps(dp2, ensure_ascii=False)
                        else:
                            pj_str = cur["payload_json"] or "{}"
                    except Exception:
                        pj_str = cur["payload_json"] or "{}"
                    self.store.update_job_locked(db, djid, status="QUEUED", payload_json=pj_str)
        running = self.store.query_all("SELECT * FROM gpu_jobs WHERE status='RUNNING' ORDER BY started_at")
        reattached, recovered, errors = 0, 0, 0
        for job in running:
            try:
                obs = self.backend.inspect_job(job)
                status = obs.get("status")
                if status == "RUNNING":
                    done_cnt = int(obs.get("n_preds_done", job["n_preds_done"]))
                    with self.store.transaction() as db:
                        cur_row = db.execute("SELECT * FROM gpu_jobs WHERE job_id=?", (job["job_id"],)).fetchone()
                        if cur_row is not None and _job_attempt_matches(dict(cur_row), job, expected_status="RUNNING"):
                            self.store.update_job_locked(db, job["job_id"], n_preds_done=done_cnt)
                    reattached += 1
                elif status == "SUCCEEDED":
                    self._settle_one(job)
                    recovered += 1
                elif status == "FAILED":
                    # Salvage any completed predictions if partial artifacts exist before requeueing missing
                    done_cnt = int(obs.get("n_preds_done", 0))
                    if done_cnt > 0:
                        self._settle_one(job, partial=True)
                        recovered += 1
                    else:
                        try:
                            payload_obj = json.loads(job.get("payload_json") or "{}")
                        except Exception:
                            payload_obj = {}
                        self._update_job_and_finalize_shard_atomic(
                            job,
                            payload_obj,
                            job_fields={
                                "status": "FAILED",
                                "error_summary": obs.get("error") or "Lost during restart",
                                "finished_at": utc_now(),
                            },
                            cached_success=False,
                            expected_running_job=job,
                        )
            except Exception:
                errors += 1
        repaired_arms = self._reconcile_unfinalized_arms()
        cleanups_replayed = self._drain_pending_job_cleanups()
        return {
            "checked": len(running),
            "reattached": reattached,
            "recovered": recovered,
            "errors": errors,
            "arms_reconciled": repaired_arms,
            "cleanups_replayed": cleanups_replayed,
        }

    def _settle_one(self, job: dict[str, Any], *, partial: bool = False) -> dict[str, Any]:
        with self._job_settle_lock(str(job["job_id"])):
            return self._settle_one_locked(job, partial=partial)

    def _settle_one_locked(self, job: dict[str, Any], *, partial: bool = False) -> dict[str, Any]:
        job_id = job["job_id"]
        scratch = self.scratch_root / job_id
        payload = json.loads(job.get("payload_json") or "{}")
        kind = str(payload.get("kind") or "")
        existing_rows = self.store.query_all(
            "SELECT * FROM gpu_jobs WHERE job_id=?",
            (job_id,),
        )
        if not existing_rows:
            return {
                "job_id": job_id,
                "kind": kind,
                "already_settled": True,
                "superseded": True,
                "l0_kept": 0,
                "total": 0,
                "purged_bytes": 0,
                "next_jobs": [],
            }
        cur_pre = existing_rows[0]
        cur_pre_st = str(cur_pre.get("status") or "").upper()
        if cur_pre_st in {"SUCCEEDED", "RECOVERED"} or _is_job_settlement_superseded(cur_pre, job, payload):
            self._drain_pending_job_cleanups()
            return {
                "job_id": job_id,
                "kind": kind,
                "already_settled": True,
                "superseded": cur_pre_st not in {"SUCCEEDED", "RECOVERED"},
                "l0_kept": 0,
                "total": int(cur_pre.get("n_preds_done") or 0),
                "purged_bytes": 0,
                "next_jobs": [],
            }
        result = self.backend.collect_and_score(job, scratch)

        # Multi-stage generator jobs (RFD4 / BindCraft2 / PPIFlow / ProteinMPNN) emit follow-up jobs
        if isinstance(result, dict) or kind in GEN_JOB_KINDS:
            res_dict = result if isinstance(result, dict) else {"summary": {"produced": 0}, "next_jobs": []}
            tar_p = scratch / "outputs.tar.gz"

            wall_sec = float(res_dict.get("wall_time_sec") or 0.0)
            obs_peak = float(res_dict["peak_vram_mb"]) if res_dict.get("peak_vram_mb") else None
            arm_snap = self.store.query_all("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],))[0]

            from src.rsi.policy import load_strategy_policy

            policy_now = load_strategy_policy(self.store)
            target_shard_min = float(policy_now.get("target_shard_minutes", 25.0))
            raw_next_jobs = list(res_dict.get("next_jobs") or [])
            summary = dict(res_dict.get("summary") or {})

            # Enforce arm-level generation halt before enqueuing follow-up generation stages (e.g. MPNN),
            # while still allowing downstream evaluation jobs (ESMFOLD2_SCORE) if candidates already passed T0.
            allowed_next_jobs = []
            halted_dropped = 0
            dropped_handoff_dirs: list[Path] = []
            for nj in raw_next_jobs:
                nj_kind = str(nj.get("kind") or "")
                if _arm_allows_dispatch(arm_snap, nj_kind):
                    allowed_next_jobs.append(nj)
                else:
                    halted_dropped += 1
                    if nj.get("handoff_dir"):
                        dropped_handoff_dirs.append(Path(nj["handoff_dir"]))
            if halted_dropped:
                summary["halted_next_jobs_dropped"] = halted_dropped

            prepared_shards: list[tuple[str, float, int, dict[str, Any]]] = []
            for nj in allowed_next_jobs:
                nj_vram = float(nj.get("requested_vram_gb") or job["requested_vram_gb"])
                avg_sec = (
                    estimate_target_inference_sec(self.store, str(job["target_id"]), nj_vram)
                    if is_eval_job_kind(nj.get("kind"))
                    else None
                )
                shards = shard_eval_job_spec(
                    nj,
                    target_id=str(job["target_id"]),
                    vram_gb=nj_vram,
                    avg_inference_sec=avg_sec,
                    target_shard_minutes=target_shard_min,
                )
                for sh in shards:
                    nj_id = sh.get("job_id") or f"job-{job['target_id']}-{uuid.uuid4().hex[:8]}"
                    prepared_shards.append((
                        str(nj_id),
                        float(sh.get("requested_vram_gb") or nj_vram),
                        int(sh.get("n_preds", 1)),
                        dict(sh),
                    ))

            # Effective Empty Round: when a generation round completes with zero passing candidates
            # (e.g., all NGLYC_MOTIF / DUPLICATE_SEQUENCE / ZERO_VALID_BACKBONES) and spawns no
            # downstream jobs, advance round_idx & stagnant_rounds so seed advances and auto-converges
            # instead of looping infinitely on the exact same seed.
            is_empty_gen_round = (
                len(raw_next_jobs) == 0
                and (kind in _TERMINAL_GEN_STAGES or bool(res_dict.get("empty_reason")))
            )
            enqueued_ids: list[str] = []
            cleanup_tok: str | None = None
            superseded_commit = False
            with self.store.transaction() as db:
                cur_job = db.execute("SELECT * FROM gpu_jobs WHERE job_id=?", (job_id,)).fetchone()
                cur_job_d = dict(cur_job) if cur_job is not None else None
                already_settled = bool(
                    cur_job_d is not None and str(cur_job_d.get("status") or "").upper() in {"SUCCEEDED", "RECOVERED"}
                )
                superseded_commit = (not already_settled) and _is_job_settlement_superseded(cur_job_d, job, payload)
                if superseded_commit:
                    enqueued_ids = []
                else:
                    if not already_settled:
                        cur_arm_row = db.execute("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],)).fetchone()
                        arm = dict(cur_arm_row) if cur_arm_row is not None else dict(arm_snap)
                        recipe = _parse_recipe(arm)
                        new_gpu_h = float(arm["gpu_hours_spent"]) + wall_sec / 3600.0
                        arm_updates: dict[str, Any] = {"gpu_hours_spent": round(new_gpu_h, 4)}

                        for nj_id, sh_vram, sh_n_preds, sh_payload in prepared_shards:
                            self.store.enqueue_job_locked(
                                db,
                                nj_id,
                                arm_id=job["arm_id"],
                                target_id=job["target_id"],
                                requested_vram_gb=sh_vram,
                                n_preds_planned=sh_n_preds,
                                payload=sh_payload,
                            )
                            enqueued_ids.append(nj_id)

                        new_payload = dict(payload)
                        if enqueued_ids:
                            new_payload["next_jobs_enqueued"] = len(enqueued_ids)

                        if is_empty_gen_round and str(arm.get("status") or "").upper() == "ACTIVE":
                            new_round = int(arm["round_idx"]) + 1
                            new_stagnant = int(arm.get("stagnant_rounds") or 0) + 1
                            arm_updates["round_idx"] = new_round
                            arm_updates["stagnant_rounds"] = new_stagnant
                            empty_reason = str(
                                res_dict.get("empty_reason")
                                or summary.get("empty_reason")
                                or "ZERO_T0_PASS_CANDIDATES"
                            )
                            recipe["empty_rounds_counted"] = int(recipe.get("empty_rounds_counted") or 0) + 1
                            empty_jids = [
                                str(x).strip()
                                for x in (recipe.get("empty_round_job_ids") or [])
                                if str(x).strip()
                            ]
                            if job_id not in empty_jids:
                                empty_jids.append(job_id)
                            recipe["empty_round_job_ids"] = empty_jids
                            recipe["last_empty_round"] = {
                                "round_idx": new_round,
                                "job_id": job_id,
                                "kind": kind,
                                "reason": empty_reason,
                                "produced": int(summary.get("produced", 0)),
                                "at": utc_now(),
                            }
                            max_empty = int(recipe.get("max_consecutive_empty_rounds", 2))
                            max_rounds = recipe.get("max_rounds")
                            if max_rounds is not None and new_round >= int(max_rounds):
                                arm_updates["status"] = "CONVERGED"
                                recipe["converged_reason"] = "MAX_ROUNDS_REACHED_ON_EMPTY_ROUND"
                            elif new_stagnant >= max_empty:
                                arm_updates["status"] = "CONVERGED"
                                recipe["converged_reason"] = f"CONSECUTIVE_EMPTY_ROUNDS:{empty_reason}"
                            arm_updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
                            new_payload["empty_round_closed"] = True
                            summary["empty_round_closed"] = True
                            summary["new_round_idx"] = new_round
                            summary["stagnant_rounds"] = new_stagnant

                        self.store.update_arm_locked(db, job["arm_id"], **arm_updates)
                        if arm_updates.get("status") == "CONVERGED" and str(arm.get("status") or "").upper() == "ACTIVE":
                            self._record_arm_converged_event_locked(
                                db,
                                arm,
                                trigger_metric="empty_round_exhausted",
                                reason=str(recipe.get("converged_reason") or "CONVERGED"),
                                new_round=int(arm_updates.get("round_idx", arm["round_idx"])),
                            )
                        self.store.update_job_locked(
                            db,
                            job_id,
                            status="RECOVERED" if partial else "SUCCEEDED",
                            observed_peak_mb=obs_peak,
                            n_preds_done=int(summary.get("produced", 0)),
                            finished_at=utc_now(),
                            payload_json=json.dumps(new_payload, ensure_ascii=False),
                        )
                    cleanup_tok = self.store.enqueue_pending_job_cleanup_locked(
                        db,
                        job_id,
                        scratch_dir=str(scratch),
                        tar_path=str(tar_p) if tar_p.is_file() else None,
                        job_snapshot=_build_cleanup_snapshot(job, new_payload if not already_settled else payload),
                    )
            if superseded_commit:
                return {
                    "job_id": job_id,
                    "kind": kind,
                    "already_settled": True,
                    "superseded": True,
                    "l0_kept": 0,
                    "total": 0,
                    "purged_bytes": 0,
                    "next_jobs": [],
                }
            for hdir in dropped_handoff_dirs:
                shutil.rmtree(hdir, ignore_errors=True)
            snap_doc = _build_cleanup_snapshot(job)
            purged = self._purge_scratch_and_ack_remote(
                snap_doc, scratch, tar_p if tar_p.is_file() else None, cleanup_token=cleanup_tok
            )
            return {
                "job_id": job_id,
                "kind": kind,
                "l0_kept": 0,
                "total": int(summary.get("produced", 0)),
                "purged_bytes": purged,
                "next_jobs": enqueued_ids,
                **summary,
            }

        scored = result
        peaks = [float(r["peak_vram_mb"]) for r in scored if r.get("peak_vram_mb")]
        obs_peak = max(peaks) if peaks else None

        enriched = []
        for rec in scored:
            # Independent zero-GPU ipSAE recomputation verification when PAE + token map available
            delta = rec.get("independent_delta")
            if delta is None and rec.get("pae") is not None and rec.get("tokens") and rec.get("input_chains"):
                recomp = independent_recompute_ipsae_min(
                    rec["pae"], rec["tokens"], rec["input_chains"],
                    pae_cutoff=float(rec.get("pae_cutoff", 10.0)),
                )
                delta = abs(float(recomp["ipsae_min"]) - float(rec["ipsae_min"] or 0.0))
                if delta > self.config.recompute_delta_max:
                    rec.setdefault("rejection_reasons", []).append("RECOMPUTE_MISMATCH")
                rec["ipsae_t_to_b"] = recomp["t_to_b"]
                rec["ipsae_b_to_t"] = recomp["b_to_t"]
                rec["ipsae_max"] = recomp["ipsae_max"]
                rec["independent_delta"] = delta

            if not rec.get("diagnostic_sig") and rec.get("structure_path") and rec.get("pae") is not None and rec.get("plddt_vec") is not None:
                diag = classify_failure_signature(
                    Path(rec["structure_path"]),
                    rec["pae"],
                    rec["plddt_vec"],
                    rec["tokens"],
                    rec["input_chains"],
                    float(rec.get("ipsae_min") or 0.0),
                )
                rec["diagnostic_sig"] = diag["signature"]
            enriched.append(rec)

        mid_rows = self.store.query_all("SELECT * FROM gpu_jobs WHERE job_id=?", (job_id,))
        mid_row = mid_rows[0] if mid_rows else None
        if _is_job_settlement_superseded(mid_row, job, payload):
            return {
                "job_id": job_id,
                "kind": kind,
                "already_settled": True,
                "superseded": True,
                "l0_kept": 0,
                "total": 0,
                "purged_bytes": 0,
                "next_jobs": [],
            }
        tar_p = scratch / "outputs.tar.gz"
        settle_res: dict[str, Any] = {
            "job_id": job_id,
            "l0_kept": 0,
            "total": 0,
            "purged_bytes": 0,
        }

        # Update arm progress & GPU accounting atomically inside DB transaction (replay-safe)
        total_sec = sum(float(r.get("inference_sec") or 0.0) for r in enriched)
        best_batch_score = max([0.0] + [float(r["ipsae_min"] or 0.0) for r in enriched])
        shard_group_id = payload.get("shard_group_id")
        is_stability_job = kind == "STABILITY_5SEED"

        cleanup_tok_eval: str | None = None
        settle_finished_at: str | None = None
        superseded_eval = False
        staged_l0_writes: list[tuple[Path, Path]] = []
        prepared_backups: list[tuple[Path, Path | None]] = []
        backup_temps: list[Path] = []
        backed_up_dsts: set[Path] = set()
        replaced_dsts: set[Path] = set()
        tx_commit_state: dict[str, Any] = {"committed": False, "commit_uncertain": False}
        try:
            with self.store.transaction(commit_state=tx_commit_state) as db:
                cur_job = db.execute("SELECT * FROM gpu_jobs WHERE job_id=?", (job_id,)).fetchone()
                cur_job_d = dict(cur_job) if cur_job is not None else None
                already_settled = bool(
                    cur_job_d is not None and str(cur_job_d.get("status") or "").upper() in {"SUCCEEDED", "RECOVERED"}
                )
                superseded_eval = (not already_settled) and _is_job_settlement_superseded(cur_job_d, job, payload)
                if not superseded_eval:
                    remaining_siblings = self._count_active_shard_siblings_locked(
                        db, str(job["arm_id"]), job_id, shard_group_id
                    )
                    is_final_shard = remaining_siblings == 0
                    if not already_settled:
                        settle_res = settle_batch_artifacts(
                            self.store,
                            job_id,
                            job["target_id"],
                            enriched,
                            scratch,
                            self.assets_root,
                            tar_path=tar_p if tar_p.is_file() else None,
                            remote_cleanup_fn=None,
                            defer_cleanup=True,
                            min_ipsae_keep=self.config.min_ipsae_keep,
                            top_k_keep=self.config.top_k_keep,
                            db=db,
                            staged_writes=staged_l0_writes,
                        )
                        cur_arm_row = db.execute("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],)).fetchone()
                        arm = dict(cur_arm_row)
                        new_gpu_h = float(arm["gpu_hours_spent"]) + total_sec / 3600.0
                        best_single = max(float(arm["best_single_score"] or 0.0), best_batch_score)
                        floor_rows = db.execute(
                            """
                            SELECT MIN(best_seed_score) AS floor_v, COUNT(*) AS n_s
                            FROM (
                                SELECT c.seq_sha256, p.seed, MAX(p.ipsae_min) AS best_seed_score
                                FROM predictions p
                                JOIN candidates c ON p.candidate_id = c.candidate_id
                                WHERE c.arm_id=? AND c.t0_pass=1 AND p.ipsae_min IS NOT NULL
                                  AND p.seed IN (42, 43, 44, 45, 46)
                                GROUP BY c.seq_sha256, p.seed
                            )
                            GROUP BY seq_sha256
                            HAVING n_s >= ?
                            ORDER BY floor_v DESC
                            LIMIT 1
                            """,
                            (job["arm_id"], FLOOR_MIN_SEEDS),
                        ).fetchall()
                        best_floor = float(floor_rows[0]["floor_v"]) if floor_rows else arm["best_floor_score"]

                        recipe = _parse_recipe(arm)
                        arm_updates: dict[str, Any] = {
                            "gpu_hours_spent": round(new_gpu_h, 4),
                            "best_single_score": round(best_single, 4),
                            "best_floor_score": round(best_floor, 4) if best_floor is not None else None,
                        }
                        legacy_finalized = {
                            str(g).strip()
                            for g in (recipe.get("finalized_shard_groups") or [])
                            if str(g).strip()
                        }
                        already_finalized = bool(
                            shard_group_id
                            and (
                                self.store.is_shard_group_finalized_locked(db, str(job["arm_id"]), str(shard_group_id))
                                or str(shard_group_id).strip() in legacy_finalized
                            )
                        )
                        if is_final_shard and not is_stability_job and not already_finalized:
                            new_round = int(arm["round_idx"]) + 1
                            arm_updates["round_idx"] = new_round
                            if enriched:
                                arm_updates["stagnant_rounds"] = 0
                            if arm["engine_mode"] in {"LOCAL_CDR_EVOLVE", "CDR_EVOLUTION"} and payload.get("evolution_round"):
                                parents = list(payload.get("parent_records") or [])
                                variants_by_cid: dict[str, dict[str, Any]] = {}
                                if shard_group_id:
                                    round_rows = db.execute(
                                        """
                                        SELECT c.candidate_id, c.sequence, MAX(p.ipsae_min) AS ipsae_min
                                        FROM candidates c
                                        JOIN predictions p ON c.candidate_id = p.candidate_id
                                        WHERE c.arm_id=? AND c.generation_round=? AND p.ipsae_min IS NOT NULL
                                        GROUP BY c.candidate_id
                                        """,
                                        (job["arm_id"], int(payload["evolution_round"])),
                                    ).fetchall()
                                    for rr in round_rows:
                                        variants_by_cid[str(rr["candidate_id"])] = {
                                            "candidate_id": str(rr["candidate_id"]),
                                            "sequence": str(rr["sequence"]),
                                            "ipsae_min": float(rr["ipsae_min"]),
                                        }
                                for r in enriched:
                                    if r.get("ipsae_min") is not None:
                                        variants_by_cid[str(r["candidate_id"])] = {
                                            "candidate_id": r["candidate_id"],
                                            "sequence": r["sequence"],
                                            "ipsae_min": float(r["ipsae_min"]),
                                        }
                                variants = list(variants_by_cid.values())
                                evo = advance_evolution_round(
                                    parents,
                                    variants,
                                    keep_top=int(recipe.get("keep_top", 2)),
                                    noise_band=self.config.noise_band,
                                    max_rounds=int(recipe.get("max_rounds", 3)),
                                    round_idx=int(payload["evolution_round"]),
                                )
                                recipe["survivors"] = [
                                    {
                                        "candidate_id": s.get("candidate_id"),
                                        "sequence": s["sequence"],
                                        "ipsae_min": float(s["ipsae_min"]),
                                    }
                                    for s in evo["survivors"]
                                ]
                                recipe["last_evolution"] = {k: v for k, v in evo.items() if k != "survivors"}
                                arm_updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
                                if evo["early_stop"]:
                                    arm_updates["status"] = "CONVERGED"
                                    recipe.setdefault("converged_reason", "EVOLUTION_EARLY_STOP")
                                    arm_updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
                                settle_res["evolution"] = recipe["last_evolution"]
                            elif recipe.get("max_rounds") is not None and new_round >= int(recipe["max_rounds"]):
                                arm_updates["status"] = "CONVERGED"
                                recipe.setdefault("converged_reason", "MAX_ROUNDS_REACHED")
                                arm_updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
                        elif not is_final_shard:
                            settle_res["shard_pending_siblings"] = remaining_siblings

                        if recipe.get("generation_halted") and str(arm.get("status") or "").upper() == "ACTIVE":
                            other_active = db.execute(
                                "SELECT 1 FROM gpu_jobs WHERE arm_id=? AND job_id != ? AND status IN ('QUEUED','DISPATCHING','RUNNING') LIMIT 1",
                                (job["arm_id"], job_id),
                            ).fetchone()
                            if not other_active:
                                arm_updates["status"] = "CONVERGED"
                                recipe.setdefault("converged_reason", "DRAINED_AFTER_GENERATION_HALT")
                                arm_updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)

                        self.store.update_arm_locked(db, job["arm_id"], **arm_updates)
                        if arm_updates.get("status") == "CONVERGED" and str(arm.get("status") or "").upper() == "ACTIVE":
                            self._record_arm_converged_event_locked(
                                db,
                                arm,
                                trigger_metric="settlement_arm_retired",
                                reason=str(recipe.get("converged_reason") or "CONVERGED"),
                                new_round=int(arm_updates.get("round_idx", arm["round_idx"])),
                            )
                        settle_finished_at = utc_now()
                        self.store.update_job_locked(
                            db,
                            job_id,
                            status="RECOVERED" if partial else "SUCCEEDED",
                            observed_peak_mb=obs_peak,
                            n_preds_done=len(enriched),
                            finished_at=settle_finished_at,
                        )
                    else:
                        settle_res["already_settled"] = True
                        settle_res["total"] = int(cur_job_d.get("n_preds_done") or 0) if cur_job_d else 0
                if not superseded_eval:
                    if is_final_shard and not is_stability_job and shard_group_id:
                        self.store.record_shard_group_finalized_locked(db, str(job["arm_id"]), str(shard_group_id))
                    cleanup_tok_eval = self.store.enqueue_pending_job_cleanup_locked(
                        db,
                        job_id,
                        scratch_dir=str(scratch),
                        tar_path=str(tar_p) if tar_p.is_file() else None,
                        job_snapshot=_build_cleanup_snapshot(job),
                    )
                for _tmp_p, dst_p in staged_l0_writes:
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    if dst_p not in backed_up_dsts:
                        backed_up_dsts.add(dst_p)
                        if dst_p.exists():
                            bak_p = dst_p.parent / f".{dst_p.name}.{uuid.uuid4().hex[:8]}.bak"
                            backup_temps.append(bak_p)
                            try:
                                os.link(dst_p, bak_p)
                            except OSError:
                                bak_tmp = dst_p.parent / f".{dst_p.name}.{uuid.uuid4().hex[:8]}.bak.tmp"
                                backup_temps.append(bak_tmp)
                                shutil.copy2(dst_p, bak_tmp)
                                os.replace(bak_tmp, bak_p)
                            prepared_backups.append((dst_p, bak_p))
                        else:
                            prepared_backups.append((dst_p, None))
                for tmp_p, dst_p in staged_l0_writes:
                    replaced_dsts.add(dst_p)
                    os.replace(tmp_p, dst_p)
        except BaseException:
            db_committed = bool(tx_commit_state.get("committed"))
            if (not db_committed) and tx_commit_state.get("commit_uncertain"):
                try:
                    if settle_finished_at:
                        jchk = self.store.query_all(
                            "SELECT status, finished_at FROM gpu_jobs WHERE job_id=?",
                            (job_id,),
                        )
                        if (
                            jchk
                            and str(jchk[0].get("status") or "").upper() in {"SUCCEEDED", "RECOVERED"}
                            and str(jchk[0].get("finished_at") or "") == settle_finished_at
                        ):
                            db_committed = True
                    if (not db_committed) and cleanup_tok_eval:
                        chk = self.store.query_all(
                            "SELECT cleanup_token FROM pending_job_cleanups WHERE job_id=?",
                            (job_id,),
                        )
                        if chk and str(chk[0].get("cleanup_token") or "") == str(cleanup_tok_eval):
                            db_committed = True
                except Exception:
                    pass
            if db_committed:
                for bp in backup_temps:
                    try:
                        bp.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
            preserved_backups: set[Path] = set()
            for dst_p, bak_p in reversed(prepared_backups):
                if dst_p in replaced_dsts:
                    if bak_p is not None:
                        try:
                            if bak_p.exists():
                                if dst_p.exists() and os.path.samefile(bak_p, dst_p):
                                    bak_p.unlink(missing_ok=True)
                                else:
                                    os.replace(bak_p, dst_p)
                                    if bak_p.exists():
                                        if dst_p.exists() and os.path.samefile(bak_p, dst_p):
                                            bak_p.unlink(missing_ok=True)
                                        else:
                                            preserved_backups.add(bak_p)
                        except OSError:
                            preserved_backups.add(bak_p)
                    else:
                        try:
                            dst_p.unlink(missing_ok=True)
                        except OSError:
                            pass
                elif bak_p is not None:
                    try:
                        bak_p.unlink(missing_ok=True)
                    except OSError:
                        pass
            for bp in backup_temps:
                if bp in preserved_backups:
                    continue
                try:
                    bp.unlink(missing_ok=True)
                except OSError:
                    pass
            assets_root_res = self.assets_root.resolve()
            for tmp_p, dst_p in staged_l0_writes:
                try:
                    tmp_p.unlink(missing_ok=True)
                except OSError:
                    pass
                for cand_dir in (dst_p.parent, dst_p.parent.parent):
                    try:
                        cand_res = cand_dir.resolve()
                        if cand_res != assets_root_res and assets_root_res in cand_res.parents:
                            cand_dir.rmdir()
                    except OSError:
                        pass
            raise
        for bp in backup_temps:
            try:
                bp.unlink(missing_ok=True)
            except OSError:
                pass
        if superseded_eval:
            return {
                "job_id": job_id,
                "kind": kind,
                "already_settled": True,
                "superseded": True,
                "l0_kept": 0,
                "total": 0,
                "purged_bytes": 0,
                "next_jobs": [],
            }
        settle_res["purged_bytes"] = self._purge_scratch_and_ack_remote(
            _build_cleanup_snapshot(job),
            scratch,
            tar_p if tar_p.is_file() else None,
            cleanup_token=cleanup_tok_eval,
        )
        return settle_res

    def _count_active_shard_siblings_locked(
        self, db: Any, arm_id: str, job_id: str | None, shard_group_id: str | None
    ) -> int:
        if not shard_group_id:
            return 0
        rem = 0
        for sib in db.execute(
            "SELECT job_id, payload_json FROM gpu_jobs WHERE arm_id=? AND status IN ('QUEUED','DISPATCHING','RUNNING')",
            (arm_id,),
        ).fetchall():
            if job_id is not None and str(sib["job_id"]) == str(job_id):
                continue
            try:
                sp = json.loads(sib["payload_json"] or "{}")
            except json.JSONDecodeError:
                continue
            if sp.get("shard_group_id") == shard_group_id:
                rem += 1
        return rem

    def _count_active_shard_siblings(
        self, arm_id: str, job_id: str, shard_group_id: str | None
    ) -> int:
        if not shard_group_id:
            return 0
        rem = 0
        for sib in self.store.query_all(
            "SELECT job_id, payload_json FROM gpu_jobs WHERE arm_id=? AND job_id != ? AND status IN ('QUEUED','DISPATCHING','RUNNING')",
            (arm_id, job_id),
        ):
            try:
                sp = json.loads(sib.get("payload_json") or "{}")
            except json.JSONDecodeError:
                continue
            if sp.get("shard_group_id") == shard_group_id:
                rem += 1
        return rem

    def _finalize_arm_for_terminal_shard_locked(
        self,
        db: Any,
        job: dict[str, Any],
        payload: dict[str, Any],
        *,
        cached_success: bool = False,
    ) -> None:
        """Atomically advance/converge the owning arm once a shard group terminates (idempotent)."""
        kind = str(payload.get("kind") or "")
        if not is_eval_job_kind(kind):
            return
        arm_row = db.execute("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],)).fetchone()
        if arm_row is None:
            return
        arm = dict(arm_row)
        recipe = _parse_recipe(arm)
        shard_group_id = payload.get("shard_group_id")
        rem = self._count_active_shard_siblings_locked(db, str(job["arm_id"]), str(job["job_id"]), shard_group_id)
        if rem > 0:
            return
        updates: dict[str, Any] = {}
        recipe_changed = False
        recorded_sg = False
        if kind != "STABILITY_5SEED" and str(arm.get("status") or "").upper() == "ACTIVE":
            legacy_finalized = {
                str(g).strip()
                for g in (recipe.get("finalized_shard_groups") or [])
                if str(g).strip()
            }
            already_finalized = bool(
                shard_group_id
                and (
                    self.store.is_shard_group_finalized_locked(db, str(job["arm_id"]), str(shard_group_id))
                    or str(shard_group_id).strip() in legacy_finalized
                )
            )
            if not already_finalized:
                had_success = cached_success
                if not had_success and shard_group_id:
                    for sib in db.execute(
                        "SELECT status, payload_json FROM gpu_jobs WHERE arm_id=? AND job_id != ? AND status IN ('SUCCEEDED','RECOVERED')",
                        (job["arm_id"], job["job_id"]),
                    ).fetchall():
                        try:
                            sp = json.loads(sib["payload_json"] or "{}")
                        except json.JSONDecodeError:
                            continue
                        if sp.get("shard_group_id") == shard_group_id:
                            had_success = True
                            break
                if had_success:
                    new_round = int(arm["round_idx"]) + 1
                    updates["round_idx"] = new_round
                    if shard_group_id:
                        self.store.record_shard_group_finalized_locked(
                            db, str(job["arm_id"]), str(shard_group_id)
                        )
                        recorded_sg = True
                    if recipe.get("max_rounds") is not None and new_round >= int(recipe["max_rounds"]):
                        updates["status"] = "CONVERGED"
                        if not recipe.get("converged_reason"):
                            recipe["converged_reason"] = "MAX_ROUNDS_REACHED"
                            recipe_changed = True
        elif shard_group_id:
            self.store.record_shard_group_finalized_locked(db, str(job["arm_id"]), str(shard_group_id))
            recorded_sg = True
        if recipe.get("generation_halted") and str(arm.get("status") or "").upper() == "ACTIVE":
            other_active = db.execute(
                "SELECT 1 FROM gpu_jobs WHERE arm_id=? AND job_id != ? AND status IN ('QUEUED','DISPATCHING','RUNNING') LIMIT 1",
                (job["arm_id"], job["job_id"]),
            ).fetchone()
            if not other_active:
                updates["status"] = "CONVERGED"
                if not recipe.get("converged_reason"):
                    recipe["converged_reason"] = "DRAINED_AFTER_GENERATION_HALT"
                    recipe_changed = True
        if recipe_changed:
            updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
        if updates:
            self.store.update_arm_locked(db, str(job["arm_id"]), **updates)
            if updates.get("status") == "CONVERGED" and str(arm.get("status") or "").upper() == "ACTIVE":
                self._record_arm_converged_event_locked(
                    db,
                    arm,
                    trigger_metric="failed_shard_arm_retired",
                    reason=str(recipe.get("converged_reason") or "CONVERGED"),
                    new_round=int(updates.get("round_idx", arm["round_idx"])),
                )
        elif recorded_sg:
            pass

    def _update_job_and_finalize_shard_atomic(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        *,
        job_fields: dict[str, Any],
        cached_success: bool = False,
        expected_running_job: dict[str, Any] | None = None,
        expected_dispatch_claim: str | None = None,
    ) -> bool:
        jid = str(job["job_id"])
        is_failed = str(job_fields.get("status") or "").upper() == "FAILED"
        scratch = self.scratch_root / jid
        cleanup_tok: str | None = None
        effective_job = dict(job)
        for k in ("host", "gpu_index", "remote_workdir", "payload_json"):
            if k in job_fields:
                effective_job[k] = job_fields[k]
        effective_payload = payload
        if "payload_json" in job_fields and job_fields["payload_json"] is not None:
            try:
                parsed_eff = json.loads(str(job_fields["payload_json"]))
                if isinstance(parsed_eff, dict):
                    effective_payload = parsed_eff
            except Exception:
                pass
        snap_doc = _build_cleanup_snapshot(effective_job, effective_payload)
        with self.store.transaction() as db:
            if expected_running_job is not None:
                cur_row = db.execute("SELECT * FROM gpu_jobs WHERE job_id=?", (jid,)).fetchone()
                if cur_row is None or not _job_attempt_matches(
                    dict(cur_row), expected_running_job, expected_status="RUNNING"
                ):
                    return False
            if expected_dispatch_claim is not None:
                if not self.store.finalize_dispatch_claim_locked(
                    db, jid, expected_dispatch_claim, **job_fields
                ):
                    return False
            else:
                self.store.update_job_locked(db, jid, **job_fields)
            self._finalize_arm_for_terminal_shard_locked(db, job, payload, cached_success=cached_success)
            if is_failed:
                cleanup_tok = self.store.enqueue_pending_job_cleanup_locked(
                    db, jid, scratch_dir=str(scratch), job_snapshot=snap_doc
                )
        if is_failed:
            self._purge_scratch_and_ack_remote(snap_doc, scratch, cleanup_token=cleanup_tok)
        return True

    def _finalize_terminal_shard_on_failure_or_cache(
        self, job: dict[str, Any], payload: dict[str, Any], *, cached_success: bool = False
    ) -> None:
        """Ensure shard groups & halted drain arms still close cleanly when the last shard fails or is all-cached."""
        with self.store.transaction() as db:
            self._finalize_arm_for_terminal_shard_locked(db, job, payload, cached_success=cached_success)

    def _record_arm_converged_event_locked(
        self,
        db: Any,
        arm: dict[str, Any],
        *,
        trigger_metric: str,
        reason: str,
        new_round: int,
    ) -> None:
        if not hasattr(self.store, "record_rsi_event"):
            return
        self.store.record_rsi_event(
            layer="L3A_ONLINE",
            target_id=arm.get("target_id"),
            trigger_metric=trigger_metric,
            before={"arm_id": arm["arm_id"], "status": "ACTIVE", "round_idx": arm.get("round_idx")},
            after={"arm_id": arm["arm_id"], "status": "CONVERGED", "round_idx": int(new_round), "reason": reason},
            verification_status="APPLIED",
            db=db,
        )

    def _reconcile_unfinalized_arms(self) -> int:
        """Close any ACTIVE arms whose final shard terminated before a crash prior to arm update."""
        arms = self.store.query_all("SELECT arm_id FROM arms WHERE status='ACTIVE'")
        repaired = 0
        for row_a in arms:
            arm_id = str(row_a["arm_id"])
            with self.store.transaction() as db:
                arm_row = db.execute("SELECT * FROM arms WHERE arm_id=? AND status='ACTIVE'", (arm_id,)).fetchone()
                if arm_row is None:
                    continue
                arm = dict(arm_row)
                recipe = _parse_recipe(arm)
                db_finalized_rows = db.execute(
                    "SELECT shard_group_id, finalized_at FROM shard_group_finalizations WHERE arm_id=?",
                    (arm_id,),
                ).fetchall()
                db_finalized_groups = {
                    str(r["shard_group_id"]).strip()
                    for r in db_finalized_rows
                    if str(r["shard_group_id"]).strip()
                }
                sg_finalized_ts: dict[str, float] = {}
                for r in db_finalized_rows:
                    sg_name = str(r["shard_group_id"]).strip()
                    f_ts = _parse_iso_epoch(r["finalized_at"])
                    if sg_name and f_ts is not None:
                        sg_finalized_ts[sg_name] = f_ts
                legacy_finalized = {
                    str(g).strip()
                    for g in (recipe.get("finalized_shard_groups") or [])
                    if str(g).strip()
                }
                finalized_groups = db_finalized_groups | legacy_finalized
                jobs = db.execute(
                    "SELECT job_id, status, n_preds_done, payload_json, started_at, finished_at FROM gpu_jobs WHERE arm_id=?",
                    (arm_id,),
                ).fetchall()
                active_groups: set[str] = set()
                has_active_job = False
                succeeded_sharded_groups: set[str] = set()
                group_latest_ts: dict[str, float] = {}
                unsharded_eval_timestamps: list[float] = []
                unsharded_succeeded_eval = 0
                all_eval_sharded_groups: set[str] = set()
                all_unsharded_eval = 0
                job_ts_by_id: dict[str, float] = {}
                counted_empty_jobs = {
                    str(jid).strip()
                    for jid in (recipe.get("empty_round_job_ids") or [])
                    if str(jid).strip()
                }
                last_empty = recipe.get("last_empty_round")
                last_empty_jid = str(last_empty.get("job_id") or "").strip() if isinstance(last_empty, dict) else ""
                if last_empty_jid:
                    counted_empty_jobs.add(last_empty_jid)
                for j in jobs:
                    st = str(j["status"] or "").upper()
                    try:
                        jp = json.loads(j["payload_json"] or "{}")
                    except json.JSONDecodeError:
                        jp = {}
                    kind = str(jp.get("kind") or "")
                    sg = str(jp.get("shard_group_id") or "").strip()
                    j_ts = _parse_iso_epoch(j["finished_at"]) or _parse_iso_epoch(j["started_at"])
                    if j_ts is not None:
                        job_ts_by_id[str(j["job_id"])] = j_ts
                    if is_eval_job_kind(kind) and kind != "STABILITY_5SEED":
                        if sg:
                            all_eval_sharded_groups.add(sg)
                        else:
                            all_unsharded_eval += 1
                    if st in {"QUEUED", "DISPATCHING", "RUNNING"}:
                        has_active_job = True
                        if sg:
                            active_groups.add(sg)
                    elif st in {"SUCCEEDED", "RECOVERED"}:
                        if is_eval_job_kind(kind) and kind != "STABILITY_5SEED":
                            if sg:
                                succeeded_sharded_groups.add(sg)
                                if j_ts is not None:
                                    group_latest_ts[sg] = max(group_latest_ts.get(sg, j_ts), j_ts)
                            else:
                                unsharded_succeeded_eval += 1
                                if j_ts is not None:
                                    unsharded_eval_timestamps.append(j_ts)
                        elif kind in _TERMINAL_GEN_STAGES:
                            jid_s = str(j["job_id"])
                            if jp.get("empty_round_closed") or (
                                int(j["n_preds_done"] or 0) == 0 and not jp.get("next_jobs_enqueued")
                            ):
                                counted_empty_jobs.add(jid_s)

                completed_sharded_groups = succeeded_sharded_groups - active_groups
                unrecorded = sorted(completed_sharded_groups - finalized_groups)
                empty_by_last_empty_round = 0
                if isinstance(last_empty, dict) and last_empty.get("round_idx") is not None:
                    last_empty_ts = _parse_iso_epoch(last_empty.get("at"))
                    if last_empty_ts is not None:
                        eval_before_last_empty = sum(
                            1
                            for sg in completed_sharded_groups
                            for ts in (group_latest_ts[sg] if sg in group_latest_ts else sg_finalized_ts.get(sg),)
                            if ts is not None and ts < last_empty_ts
                        ) + sum(1 for ets in unsharded_eval_timestamps if ets < last_empty_ts)
                        explicit_empty_after_last = sum(
                            1
                            for ejid in counted_empty_jobs
                            if ejid != last_empty_jid
                            and job_ts_by_id.get(ejid) is not None
                            and job_ts_by_id[ejid] > last_empty_ts
                        )
                        empty_by_last_empty_round = max(
                            0,
                            int(last_empty["round_idx"]) - eval_before_last_empty,
                        ) + explicit_empty_after_last
                empty_gen_rounds = max(
                    int(recipe.get("empty_rounds_counted") or 0),
                    len(counted_empty_jobs),
                    empty_by_last_empty_round,
                )
                total_completed_rounds = len(completed_sharded_groups) + unsharded_succeeded_eval + empty_gen_rounds
                current_round = int(arm["round_idx"])
                deficit = max(0, total_completed_rounds - current_round)
                advance = deficit

                updates: dict[str, Any] = {}
                recipe_changed = False
                new_round = current_round + advance
                if advance > 0:
                    updates["round_idx"] = new_round
                for sg in sorted(completed_sharded_groups - db_finalized_groups):
                    self.store.record_shard_group_finalized_locked(db, arm_id, sg)
                if recipe.get("max_rounds") is not None and new_round >= int(recipe["max_rounds"]):
                    updates["status"] = "CONVERGED"
                    if not recipe.get("converged_reason"):
                        recipe["converged_reason"] = "MAX_ROUNDS_REACHED"
                        recipe_changed = True
                if recipe.get("generation_halted") and not has_active_job:
                    updates["status"] = "CONVERGED"
                    if not recipe.get("converged_reason"):
                        recipe["converged_reason"] = "DRAINED_AFTER_GENERATION_HALT"
                        recipe_changed = True
                if recipe_changed:
                    updates["recipe_json"] = json.dumps(recipe, ensure_ascii=False)
                if updates:
                    self.store.update_arm_locked(db, arm_id, **updates)
                    if updates.get("status") == "CONVERGED":
                        self._record_arm_converged_event_locked(
                            db,
                            arm,
                            trigger_metric="startup_reconcile_retired",
                            reason=str(recipe.get("converged_reason") or "CONVERGED"),
                            new_round=new_round,
                        )
                    repaired += 1
        return repaired

    def _gpu_uses_dispatch_key(self, gpu: dict[str, Any] | None) -> bool:
        if hasattr(self.backend, "gpu_supports_dispatch_recovery"):
            return bool(self.backend.gpu_supports_dispatch_recovery(gpu))
        return hasattr(self.backend, "recover_pending_dispatch")

    def _select_gpu(
        self,
        gpus: list[dict[str, Any]],
        occupied: set[tuple[str, int]],
        req_vram_gb: float,
        *,
        required_env: str | None = None,
    ) -> dict[str, Any] | None:
        eligible = []
        small_class = req_vram_gb <= 10.0
        for g in gpus:
            key = (str(g["host"]), int(g["gpu_index"]))
            if key in occupied:
                continue
            status = g.get("status", "FREE")
            if status not in {"FREE", "PARTIAL"}:
                continue
            if int(g.get("existing_reservations") or 0) > 0:
                continue
            if status == "PARTIAL" and g.get("recent_samples_ok") is False:
                continue
            if required_env and g.get("validated_envs") is not None and required_env not in g["validated_envs"]:
                continue
            free_gb = float(g.get("free_vram_gb") or 0.0)
            min_vram_gb = float(g.get("min_vram_gb") or 0.0)
            if req_vram_gb < min_vram_gb:
                continue
            req = req_vram_gb * 1.1 + 1.0 if status == "PARTIAL" else req_vram_gb
            if free_gb < req:
                continue
            if float(g.get("util_pct") or 0.0) > 20.0:
                continue
            priority = int(g.get("provider_priority") or 0)
            if small_class:
                # Prefer already-partial GPUs with smaller remaining headroom so 24G FREE cards stay for ESMFold2
                rank = (priority, status == "PARTIAL", -free_gb if status == "PARTIAL" else free_gb)
            else:
                rank = (priority, status == "FREE", free_gb)
            eligible.append((rank, g))
        if not eligible:
            return None
        eligible.sort(key=lambda item: item[0], reverse=True)
        return eligible[0][1]

    def tick(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Execute one non-blocking cycle: collect -> GC -> promote/refill -> dispatch."""
        if dry_run:
            # Strict side-effect-free read-only preview (no DB writes, no settlement, no GC, no enqueue)
            running = self.store.query_all("SELECT job_id, arm_id, target_id, host, gpu_index FROM gpu_jobs WHERE status='RUNNING'")
            queued = self.store.query_all(
                """
                SELECT j.job_id, j.arm_id, j.target_id, j.requested_vram_gb, j.payload_json, a.priority_ucb
                FROM gpu_jobs j JOIN arms a ON j.arm_id = a.arm_id
                WHERE j.status='QUEUED' ORDER BY a.priority_ucb DESC, j.started_at ASC
                """
            )
            try:
                probe_params = inspect.signature(self.backend.probe_gpus).parameters
                accepts_persist = ("persist" in probe_params) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in probe_params.values()
                )
            except (TypeError, ValueError):
                accepts_persist = False
            gpus = self.backend.probe_gpus(persist=False) if accepts_persist else self.backend.probe_gpus()
            avail_gpus = [g for g in gpus if g.get("status") in {"FREE", "PARTIAL"}]
            return {
                "dry_run": True,
                "settled": 0,
                "failed": [],
                "refilled": [],
                "dispatched": [],
                "running_count": len(running),
                "queued_count": len(queued),
                "available_gpus": len(avail_gpus),
                "quota": self.store.get_flag("disk_hold", {"active": False}),
            }

        settled, failed, dispatched, refilled = [], [], [], []

        # 1. Inspect running GPU jobs (isolated per job so a missing provider never blocks cleanup or dispatch)
        running = self.store.query_all("SELECT * FROM gpu_jobs WHERE status='RUNNING'")
        occupied: set[tuple[str, int]] = set()
        for job in running:
            try:
                obs = self.backend.inspect_job(job)
                st = obs.get("status")
                if st == "SUCCEEDED":
                    settled.append(self._settle_one(job))
                elif st == "FAILED":
                    done_cnt = int(obs.get("n_preds_done", 0))
                    if done_cnt > 0:
                        settled.append(self._settle_one(job, partial=True))
                    else:
                        err_text = str(obs.get("error") or "FAILED")
                        payload_obj = json.loads(job.get("payload_json") or "{}")
                        retries = int(payload_obj.get("retry_count") or 0)
                        if (
                            payload_obj.get("kind") == "ESMFOLD2_SCORE"
                            and retries < 1
                            and ("memory" in err_text.lower() or "cuda" in err_text.lower())
                        ):
                            old_cleanup_key = f"{job['job_id']}#retry-{retries}"
                            old_job_snapshot = _build_cleanup_snapshot(job, payload_obj)
                            need_old_cleanup = bool(job.get("remote_workdir") or payload_obj.get("hub_job_id"))
                            payload_obj["retry_count"] = retries + 1
                            payload_obj.pop("provider_id", None)
                            payload_obj.pop("hub_job_id", None)
                            payload_obj.pop("hub_provider_id", None)
                            payload_obj.pop("hub_node", None)
                            payload_obj.pop("hub_gpu_index", None)
                            payload_obj.pop("pending_dispatch_key", None)
                            payload_obj.pop("cluster_plan", None)
                            payload_obj.pop("stage_meta", None)
                            requeued = False
                            retry_cleanup_tok: str | None = None
                            with self.store.transaction() as db:
                                cur_row = db.execute(
                                    "SELECT * FROM gpu_jobs WHERE job_id=?",
                                    (job["job_id"],),
                                ).fetchone()
                                if cur_row is not None and _job_attempt_matches(
                                    dict(cur_row), job, expected_status="RUNNING"
                                ):
                                    if need_old_cleanup:
                                        retry_cleanup_tok = self.store.enqueue_pending_job_cleanup_locked(
                                            db,
                                            old_cleanup_key,
                                            scratch_dir=None,
                                            job_snapshot=old_job_snapshot,
                                        )
                                    self.store.update_job_locked(
                                        db,
                                        job["job_id"],
                                        status="QUEUED",
                                        host=None,
                                        gpu_index=None,
                                        pid=None,
                                        remote_workdir=None,
                                        error_summary=err_text,
                                        payload_json=json.dumps(payload_obj, ensure_ascii=False),
                                    )
                                    requeued = True
                            if requeued and need_old_cleanup:
                                self._purge_scratch_and_ack_remote(
                                    old_job_snapshot,
                                    None,
                                    cleanup_key=old_cleanup_key,
                                    cleanup_token=retry_cleanup_tok,
                                )
                        else:
                            updated_fail = self._update_job_and_finalize_shard_atomic(
                                job,
                                payload_obj,
                                job_fields={
                                    "status": "FAILED",
                                    "error_summary": err_text,
                                    "finished_at": utc_now(),
                                },
                                cached_success=False,
                                expected_running_job=job,
                            )
                            if updated_fail:
                                failed.append(job["job_id"])
                                recent_statuses = [
                                    r["status"]
                                    for r in self.store.query_all(
                                        "SELECT status FROM gpu_jobs WHERE arm_id=? ORDER BY started_at DESC LIMIT 3",
                                        (job["arm_id"],),
                                    )
                                ]
                                if len(recent_statuses) >= 3 and all(s == "FAILED" for s in recent_statuses):
                                    self.store.update_arm(job["arm_id"], status="PAUSED")
                else:
                    obs_fields: dict[str, Any] = {
                        "n_preds_done": int(obs.get("n_preds_done", job["n_preds_done"])),
                    }
                    if "host" in obs:
                        eff_host = str(obs["host"]) if obs.get("host") is not None else None
                        eff_gidx = (
                            int(obs["gpu_index"])
                            if (eff_host is not None and obs.get("gpu_index") is not None)
                            else None
                        )
                        if eff_host != job.get("host") or eff_gidx != job.get("gpu_index"):
                            obs_fields["host"] = eff_host
                            obs_fields["gpu_index"] = eff_gidx
                    else:
                        eff_host = str(job["host"]) if job.get("host") is not None else None
                        eff_gidx = int(job["gpu_index"]) if job.get("gpu_index") is not None else None
                    with self.store.transaction() as db:
                        cur_row = db.execute("SELECT * FROM gpu_jobs WHERE job_id=?", (job["job_id"],)).fetchone()
                        if cur_row is not None and _job_attempt_matches(
                            dict(cur_row), job, expected_status="RUNNING"
                        ):
                            self.store.update_job_locked(db, job["job_id"], **obs_fields)
                            if eff_host is not None and eff_gidx is not None:
                                occupied.add((eff_host, eff_gidx))
                        elif cur_row is not None and str(cur_row["status"] or "").upper() == "RUNNING":
                            ch, cg = cur_row["host"], cur_row["gpu_index"]
                            if ch is not None and cg is not None:
                                occupied.add((str(ch), int(cg)))
            except Exception:
                if job.get("host") is not None and job.get("gpu_index") is not None:
                    occupied.add((str(job["host"]), int(job["gpu_index"])))

        self._drain_pending_job_cleanups()

        # 2. Enforce 4-tier disk quota (10 GB soft GC / 20 GB hard DISK_HOLD)
        quota = enforce_disk_quota(
            self.config.root_dir,
            self.store,
            soft_gb=self.config.soft_disk_gb,
            hard_gb=self.config.hard_disk_gb,
            top_k_keep=self.config.top_k_keep,
            min_ipsae_keep=self.config.min_ipsae_keep,
        )
        disk_hold = bool(quota["disk_hold"])

        # 3. Probe GPUs & read dynamic strategy_policy (gen:eval slot ratio + promotion bounds)
        from src.rsi.policy import load_strategy_policy

        policy = load_strategy_policy(self.store)
        eff_promote_min = float(policy.get("promote_min_ipsae", self.config.promote_min_ipsae))
        gen_eval_ratio = float(policy.get("gen_eval_slot_ratio", 0.40))

        gpus = self.backend.probe_gpus()
        avail_count = sum(1 for g in gpus if g.get("status") in {"FREE", "PARTIAL"})
        queued = self.store.query_all(
            """
            SELECT j.*, a.priority_ucb FROM gpu_jobs j
            JOIN arms a ON j.arm_id = a.arm_id
            WHERE j.status='QUEUED'
            ORDER BY a.priority_ucb DESC, j.started_at ASC
            """
        )

        if not disk_hold and self.generator is not None:
            # First promote top single-seed hits to 5-seed verification
            active_arms = self.store.query_all(
                "SELECT * FROM arms WHERE status='ACTIVE' ORDER BY priority_ucb DESC, updated_at ASC"
            )
            busy_arm_ids = {
                j["arm_id"]
                for j in self.store.query_all(
                    "SELECT arm_id FROM gpu_jobs WHERE status IN ('QUEUED','DISPATCHING','RUNNING')"
                )
            }
            for arm in active_arms:
                if len(queued) >= max(2, 2 * max(1, avail_count)):
                    break
                if arm["arm_id"] in busy_arm_ids:
                    continue
                target_row = self.store.query_all(
                    "SELECT calibrated_vram_gb FROM targets WHERE target_id=?", (arm["target_id"],)
                )[0]
                vram_gb = float(target_row["calibrated_vram_gb"] or 18.0)

                target_shard_min = float(policy.get("target_shard_minutes", 25.0))
                promo = _score_promotion_candidates(
                    self.store,
                    arm["arm_id"],
                    self.config.promote_top_k_5seed,
                    min_ipsae=eff_promote_min,
                )
                if promo:
                    # Group promoted unique sequences by exact missing seed tuple so we never re-run existing seeds
                    by_missing_seeds: dict[tuple[int, ...], list[str]] = {}
                    for p in promo:
                        m_seeds = tuple(int(s) for s in (p.get("missing_seeds") or [43, 44, 45, 46]))
                        by_missing_seeds.setdefault(m_seeds, []).append(str(p["candidate_id"]))
                    avg_sec = estimate_target_inference_sec(self.store, str(arm["target_id"]), vram_gb)
                    for m_seeds, cids in by_missing_seeds.items():
                        promo_spec = {
                            "kind": "STABILITY_5SEED",
                            "environment": "env_esmfold2_full",
                            "candidate_ids": cids,
                            "candidates": cids,
                            "seeds": list(m_seeds),
                            "n_preds": len(cids) * len(m_seeds),
                        }
                        promo_shards = shard_eval_job_spec(
                            promo_spec,
                            target_id=str(arm["target_id"]),
                            vram_gb=vram_gb,
                            avg_inference_sec=avg_sec,
                            target_shard_minutes=target_shard_min,
                        )
                        for sh in promo_shards:
                            jid = f"job-5seed-{arm['target_id']}-{uuid.uuid4().hex[:8]}"
                            self.store.enqueue_job(
                                jid,
                                arm_id=arm["arm_id"],
                                target_id=arm["target_id"],
                                requested_vram_gb=vram_gb,
                                n_preds_planned=int(sh.get("n_preds", 1)),
                                payload=sh,
                            )
                            refilled.append(jid)
                    busy_arm_ids.add(arm["arm_id"])
                    queued = self.store.query_all("SELECT j.*, a.priority_ucb FROM gpu_jobs j JOIN arms a ON j.arm_id=a.arm_id WHERE j.status='QUEUED' ORDER BY a.priority_ucb DESC")
                    continue

                if not _arm_allows_new_generation(arm):
                    continue
                batch_spec = self.generator.produce_next_batch(arm, self.store)
                if batch_spec:
                    req_v = float(batch_spec.get("requested_vram_gb", vram_gb))
                    avg_sec = (
                        estimate_target_inference_sec(self.store, str(arm["target_id"]), req_v)
                        if is_eval_job_kind(batch_spec.get("kind"))
                        else None
                    )
                    batch_shards = shard_eval_job_spec(
                        batch_spec,
                        target_id=str(arm["target_id"]),
                        vram_gb=req_v,
                        avg_inference_sec=avg_sec,
                        target_shard_minutes=target_shard_min,
                    )
                    for sh in batch_shards:
                        jid = f"job-{arm['target_id']}-{uuid.uuid4().hex[:8]}"
                        self.store.enqueue_job(
                            jid,
                            arm_id=arm["arm_id"],
                            target_id=arm["target_id"],
                            requested_vram_gb=float(sh.get("requested_vram_gb", req_v)),
                            n_preds_planned=int(sh.get("n_preds", 1)),
                            payload=sh,
                        )
                        refilled.append(jid)
                    busy_arm_ids.add(arm["arm_id"])
                    queued = self.store.query_all("SELECT j.*, a.priority_ucb FROM gpu_jobs j JOIN arms a ON j.arm_id=a.arm_id WHERE j.status='QUEUED' ORDER BY a.priority_ucb DESC")

        # 4. Re-attach pending accepted dispatches (even under disk_hold), then dispatch QUEUED jobs when quota allows
        if not dry_run:
            settled_ids = {s.get("job_id") for s in settled}
            failed_set = set(failed)
            still_running = [
                j for j in running if j["job_id"] not in settled_ids and j["job_id"] not in failed_set
            ]
            active_now = len(still_running)
            running_gen = sum(
                1 for j in still_running if not is_eval_job_kind(json.loads(j.get("payload_json") or "{}").get("kind"))
            )
            running_eval = active_now - running_gen

            max_c = max(1, int(self.config.max_concurrent))
            target_gen_slots = max(1, round(max_c * gen_eval_ratio)) if max_c >= 2 else 1
            target_eval_slots = max(1, max_c - target_gen_slots) if max_c >= 2 else 1

            dispatched_ids: set[str] = set()

            arm_map = {
                str(a["arm_id"]): a
                for a in self.store.query_all("SELECT * FROM arms")
            }

            def _apply_launch_outcome(
                jid: str,
                fresh_job: dict[str, Any],
                fresh_payload: dict[str, Any],
                claim_tok: str,
                gpu: dict[str, Any] | None,
                launch: dict[str, Any],
            ) -> bool:
                nonlocal active_now, running_gen, running_eval
                fresh_kind = str(fresh_payload.get("kind") or "")
                if launch.get("status") == "SUCCEEDED_CACHED":
                    updated_cached = self._update_job_and_finalize_shard_atomic(
                        fresh_job,
                        fresh_payload,
                        job_fields={
                            "status": "SUCCEEDED",
                            "n_preds_done": int(fresh_job.get("n_preds_planned") or 0),
                            "error_summary": None,
                            "started_at": utc_now(),
                            "finished_at": utc_now(),
                        },
                        cached_success=True,
                        expected_dispatch_claim=claim_tok,
                    )
                    if updated_cached:
                        dispatched_ids.add(jid)
                    return False
                if launch.get("status") == "RUNNING":
                    if "host" in launch:
                        host = str(launch["host"]) if launch.get("host") is not None else None
                        gidx = (
                            int(launch["gpu_index"])
                            if (host is not None and launch.get("gpu_index") is not None)
                            else None
                        )
                    elif gpu is not None:
                        host = str(gpu["host"])
                        gidx = int(gpu["gpu_index"])
                    else:
                        host = None
                        gidx = None
                    update_fields: dict[str, Any] = {
                        "status": "RUNNING",
                        "host": host,
                        "gpu_index": gidx,
                        "pid": launch.get("pid"),
                        "remote_workdir": launch.get("remote_workdir"),
                        "started_at": fresh_job.get("started_at") or utc_now(),
                    }
                    if launch.get("payload_json") is not None:
                        update_fields["payload_json"] = launch["payload_json"]
                    with self.store.transaction() as db:
                        claimed_ok = self.store.finalize_dispatch_claim_locked(
                            db, jid, claim_tok, **update_fields
                        )
                    if not claimed_ok:
                        return False
                    if host is not None and gidx is not None:
                        occupied.add((host, gidx))
                    if gpu is not None and gpu.get("host") is not None and gpu.get("gpu_index") is not None:
                        occupied.add((str(gpu["host"]), int(gpu["gpu_index"])))
                    active_now += 1
                    if is_eval_job_kind(fresh_kind):
                        running_eval += 1
                    else:
                        running_gen += 1
                    dispatched_ids.add(jid)
                    dispatched.append({"job_id": jid, "host": host, "gpu_index": gidx})
                    return True
                if launch.get("status") == "FAILED":
                    fail_fields: dict[str, Any] = {
                        "status": "FAILED",
                        "error_summary": launch.get("error") or "DISPATCH_FAILED",
                        "finished_at": utc_now(),
                    }
                    if launch.get("remote_workdir") is not None:
                        fail_fields["remote_workdir"] = launch["remote_workdir"]
                    if "host" in launch:
                        fhost = str(launch["host"]) if launch.get("host") is not None else None
                        fgidx = (
                            int(launch["gpu_index"])
                            if (fhost is not None and launch.get("gpu_index") is not None)
                            else None
                        )
                        fail_fields["host"] = fhost
                        fail_fields["gpu_index"] = fgidx
                    elif launch.get("remote_workdir") is not None and gpu is not None:
                        if gpu.get("host") is not None:
                            fail_fields["host"] = str(gpu["host"])
                        if gpu.get("gpu_index") is not None:
                            fail_fields["gpu_index"] = int(gpu["gpu_index"])
                    if launch.get("payload_json") is not None:
                        fail_fields["payload_json"] = launch["payload_json"]
                    updated_df = self._update_job_and_finalize_shard_atomic(
                        fresh_job,
                        fresh_payload,
                        job_fields=fail_fields,
                        cached_success=False,
                        expected_dispatch_claim=claim_tok,
                    )
                    if updated_df:
                        dispatched_ids.add(jid)
                    return False
                self.store.release_dispatch_claim(
                    jid,
                    claim_tok,
                    error_summary=(launch.get("error") or launch.get("status")) if launch.get("status") == "BLOCKED" else None,
                    payload_json=launch.get("payload_json"),
                    drop_dispatch_key=bool(launch.get("drop_dispatch_key")),
                )
                return False

            # Pre-dispatch sweep: re-attach any QUEUED jobs whose pending_dispatch_key already exists on Hub
            # even when 0 free GPUs remain (e.g. accepted Hub job itself holds the sole GPU lease).
            if hasattr(self.backend, "recover_pending_dispatch"):
                for job in queued:
                    try:
                        qp = json.loads(job.get("payload_json") or "{}")
                    except Exception:
                        qp = {}
                    if not (isinstance(qp, dict) and str(qp.get("pending_dispatch_key") or "").strip()):
                        continue
                    qjid = str(job["job_id"])
                    with self._job_dispatch_lock(qjid, blocking=False) as got_lock:
                        if not got_lock:
                            continue
                        claimed = self.store.claim_queued_job_for_dispatch_row(qjid, create_dispatch_key=False)
                        if claimed is None:
                            continue
                        claim_tok, fresh_job = claimed
                        try:
                            fresh_payload = json.loads(fresh_job.get("payload_json") or "{}")
                            if not isinstance(fresh_payload, dict):
                                fresh_payload = {}
                        except Exception:
                            fresh_payload = {}
                        try:
                            rec = self.backend.recover_pending_dispatch(fresh_job)
                        except Exception as exc:
                            self.store.release_dispatch_claim(qjid, claim_tok, error_summary=str(exc)[:300])
                            dispatched_ids.add(qjid)
                            continue
                        if rec is None:
                            self.store.release_dispatch_claim(qjid, claim_tok)
                            continue
                        _apply_launch_outcome(qjid, fresh_job, fresh_payload, claim_tok, None, rec)
                        if rec.get("status") == "BLOCKED":
                            dispatched_ids.add(qjid)

            if not disk_hold:
                def _try_dispatch(job: dict[str, Any]) -> bool:
                    jpayload = json.loads(job.get("payload_json") or "{}")
                    jkind = str(jpayload.get("kind") or "")
                    arm_row = arm_map.get(str(job["arm_id"]))
                    if not _arm_allows_dispatch(arm_row, jkind):
                        return False
                    gpu = self._select_gpu(
                        gpus,
                        occupied,
                        float(job["requested_vram_gb"]),
                        required_env=jpayload.get("environment"),
                    )
                    if gpu is None:
                        return False
                    jid = str(job["job_id"])
                    with self._job_dispatch_lock(jid, blocking=False) as got_lock:
                        if not got_lock:
                            return False
                        uses_key = self._gpu_uses_dispatch_key(gpu)
                        claimed = self.store.claim_queued_job_for_dispatch_row(
                            jid, create_dispatch_key=uses_key
                        )
                        if claimed is None:
                            return False
                        claim_tok, fresh_job = claimed
                        try:
                            fresh_payload = json.loads(fresh_job.get("payload_json") or "{}")
                            if not isinstance(fresh_payload, dict):
                                fresh_payload = {}
                        except Exception:
                            fresh_payload = {}
                        is_fresh_key = bool(fresh_payload.get("_dispatch_key_fresh"))
                        existing_pending_key = (not is_fresh_key) and bool(
                            str(fresh_payload.get("pending_dispatch_key") or "").strip()
                        )
                        if existing_pending_key:
                            if hasattr(self.backend, "recover_pending_dispatch"):
                                try:
                                    rec = self.backend.recover_pending_dispatch(fresh_job)
                                except Exception as exc:
                                    self.store.release_dispatch_claim(
                                        jid, claim_tok, error_summary=str(exc)[:300]
                                    )
                                    dispatched_ids.add(jid)
                                    return False
                                if rec is not None:
                                    launched_ok = _apply_launch_outcome(
                                        jid, fresh_job, fresh_payload, claim_tok, None, rec
                                    )
                                    dispatched_ids.add(jid)
                                    return launched_ok
                            if not self._gpu_uses_dispatch_key(gpu):
                                hub_gpu = self._select_gpu(
                                    [g for g in gpus if self._gpu_uses_dispatch_key(g)],
                                    occupied,
                                    float(fresh_job["requested_vram_gb"]),
                                    required_env=fresh_payload.get("environment"),
                                )
                                if hub_gpu is None:
                                    self.store.release_dispatch_claim(jid, claim_tok)
                                    dispatched_ids.add(jid)
                                    return False
                                gpu = hub_gpu
                        fresh_kind = str(fresh_payload.get("kind") or "")
                        fresh_arms = self.store.query_all("SELECT * FROM arms WHERE arm_id=?", (fresh_job["arm_id"],))
                        fresh_arm = fresh_arms[0] if fresh_arms else None
                        if not _arm_allows_dispatch(fresh_arm, fresh_kind):
                            self.store.release_dispatch_claim(
                                jid, claim_tok, drop_dispatch_key=is_fresh_key
                            )
                            return False
                        if (
                            float(fresh_job["requested_vram_gb"]) != float(job["requested_vram_gb"])
                            or fresh_payload.get("environment") != jpayload.get("environment")
                        ):
                            cand_gpus = (
                                [g for g in gpus if self._gpu_uses_dispatch_key(g)]
                                if existing_pending_key
                                else gpus
                            )
                            gpu = self._select_gpu(
                                cand_gpus,
                                occupied,
                                float(fresh_job["requested_vram_gb"]),
                                required_env=fresh_payload.get("environment"),
                            )
                            if gpu is None:
                                self.store.release_dispatch_claim(
                                    jid, claim_tok, drop_dispatch_key=is_fresh_key
                                )
                                return False
                            new_uses_key = self._gpu_uses_dispatch_key(gpu)
                            if new_uses_key and not str(fresh_payload.get("pending_dispatch_key") or "").strip():
                                updated_row = self.store.ensure_dispatch_key_for_claim(jid, claim_tok)
                                if updated_row is None:
                                    return False
                                fresh_job = updated_row
                                fresh_payload = json.loads(fresh_job.get("payload_json") or "{}")
                                is_fresh_key = bool(fresh_payload.get("_dispatch_key_fresh"))
                            elif (not new_uses_key) and is_fresh_key:
                                updated_row = self.store.clear_fresh_dispatch_key_for_claim(jid, claim_tok)
                                if updated_row is None:
                                    return False
                                fresh_job = updated_row
                                fresh_payload = json.loads(fresh_job.get("payload_json") or "{}")
                                is_fresh_key = False
                        try:
                            launch = self.backend.dispatch_job(fresh_job, gpu)
                        except Exception as exc:
                            raw_sc = getattr(exc, "status_code", None)
                            drop_exc_key = bool(
                                raw_sc is not None
                                and (
                                    (is_fresh_key and 400 <= int(raw_sc) < 500 and int(raw_sc) not in {408, 429})
                                    or int(raw_sc) == 400
                                )
                            )
                            if (
                                drop_exc_key
                                and str(fresh_payload.get("pending_dispatch_key") or "").strip()
                                and hasattr(self.backend, "recover_pending_dispatch")
                            ):
                                try:
                                    rec = self.backend.recover_pending_dispatch(fresh_job)
                                except Exception:
                                    rec = {"status": "BLOCKED"}
                                if rec is not None:
                                    if str(rec.get("status") or "").upper() in {"RUNNING", "FAILED"}:
                                        launched_ok = _apply_launch_outcome(
                                            jid, fresh_job, fresh_payload, claim_tok, None, rec
                                        )
                                        dispatched_ids.add(jid)
                                        return launched_ok
                                    drop_exc_key = False
                            self.store.release_dispatch_claim(
                                jid,
                                claim_tok,
                                error_summary=str(exc)[:300],
                                drop_dispatch_key=drop_exc_key,
                            )
                            dispatched_ids.add(jid)
                            return False
                        launched_ok = _apply_launch_outcome(jid, fresh_job, fresh_payload, claim_tok, gpu, launch)
                        dispatched_ids.add(jid)
                        return launched_ok

                # Pass 1: Respect dynamic gen:eval slot quota so neither generation nor referee evaluation starves
                for job in queued:
                    if active_now >= max_c:
                        break
                    if job["job_id"] in dispatched_ids:
                        continue
                    jkind = json.loads(job.get("payload_json") or "{}").get("kind")
                    is_eval = is_eval_job_kind(jkind)
                    if is_eval and running_eval >= target_eval_slots:
                        continue
                    if not is_eval and running_gen >= target_gen_slots:
                        continue
                    _try_dispatch(job)

                # Pass 2: Work-conserving overflow — fill any remaining slots so zero GPUs sit idle
                for job in queued:
                    if active_now >= max_c:
                        break
                    if job["job_id"] in dispatched_ids:
                        continue
                    _try_dispatch(job)

        return {
            "settled": len(settled),
            "failed": failed,
            "refilled": refilled,
            "dispatched": dispatched,
            "quota": quota,
        }

"""Never-blocking pure-Python flywheel runner (zero LLM calls on the hot path)."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any
import uuid

from src.core.gc import enforce_disk_quota, settle_batch_artifacts
from src.core.store import FLOOR_MIN_SEEDS, OFFICIAL_SEEDS, FlywheelStore, utc_now
from src.science.generators.local_cdr_evolve import advance_evolution_round
from src.science.scoring.diagnostics import classify_failure_signature, independent_recompute_ipsae_min
from src.worker.engine_registry import GEN_JOB_KINDS, is_eval_job_kind
from src.worker.reconciler import FlywheelReconcilerMixin
from src.worker.sharding import (
    ComputeBackend,
    RunnerConfig,
    WorkGenerator,
    _TERMINAL_GEN_STAGES,
    _arm_allows_dispatch,
    _arm_allows_new_generation,
    _build_cleanup_snapshot,
    _is_job_settlement_superseded,
    _job_attempt_matches,
    _parse_iso_epoch,
    _parse_recipe,
    _score_promotion_candidates,
    _validate_cleanup_job_doc,
    estimate_target_inference_sec,
    shard_eval_job_spec,
)

_SETTLE_LOCKS_GUARD = threading.Lock()
_SETTLE_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_DISPATCH_LOCKS_GUARD = threading.Lock()
_DISPATCH_LOCKS: dict[tuple[str, str], threading.Lock] = {}


class FlywheelRunner(FlywheelReconcilerMixin):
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
                                    stagnant_rounds=int(arm.get("stagnant_rounds") or 0),
                                    stagnant_limit=int(recipe.get("stagnant_limit", 2)),
                                )
                                arm_updates["stagnant_rounds"] = int(evo.get("stagnant_rounds") or 0)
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
                    hub_st = obs.get("hub_status")
                    if hub_st is not None:
                        try:
                            cur_payload = json.loads(job.get("payload_json") or "{}")
                        except Exception:
                            cur_payload = {}
                        if isinstance(cur_payload, dict) and cur_payload.get("hub_status") != str(hub_st).upper():
                            cur_payload["hub_status"] = str(hub_st).upper()
                            obs_fields["payload_json"] = json.dumps(cur_payload, ensure_ascii=False)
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
            running_by_target: dict[str, int] = {}
            for j in still_running:
                tid_r = str(j.get("target_id") or "")
                if tid_r:
                    running_by_target[tid_r] = running_by_target.get(tid_r, 0) + 1

            max_c = max(1, int(self.config.max_concurrent))
            target_gen_slots = max(1, round(max_c * gen_eval_ratio)) if max_c >= 2 else 1
            target_eval_slots = max(1, max_c - target_gen_slots) if max_c >= 2 else 1
            slow_cap = max(1, int(policy.get("max_concurrent_slow_target", self.config.max_concurrent_slow_target)))
            slow_sec_thresh = float(self.config.slow_target_eval_sec_threshold)
            per_target_soft_cap = max(2, max_c // 3) if max_c >= 6 else max_c
            _slow_target_cache: dict[str, bool] = {}

            def _is_slow_target(tid: str, req_vram: float) -> bool:
                if tid not in _slow_target_cache:
                    est = estimate_target_inference_sec(self.store, tid, req_vram)
                    _slow_target_cache[tid] = est >= slow_sec_thresh
                return _slow_target_cache[tid]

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
                    tid_launched = str(fresh_job.get("target_id") or "")
                    if tid_launched:
                        running_by_target[tid_launched] = running_by_target.get(tid_launched, 0) + 1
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

                # Pass 1: Respect dynamic gen:eval slot quota & per-target/slow-target fairness caps
                queued_targets = {str(j.get("target_id") or "") for j in queued}
                other_active_targets = {
                    str(a.get("target_id") or "")
                    for a in arm_map.values()
                    if str(a.get("status") or "").upper() == "ACTIVE" and a.get("target_id")
                }
                for job in queued:
                    if active_now >= max_c:
                        break
                    if job["job_id"] in dispatched_ids:
                        continue
                    jpayload_p1 = json.loads(job.get("payload_json") or "{}")
                    jkind = jpayload_p1.get("kind")
                    is_eval = is_eval_job_kind(jkind)
                    if is_eval and running_eval >= target_eval_slots:
                        continue
                    if not is_eval and running_gen >= target_gen_slots:
                        continue
                    jtid = str(job.get("target_id") or "")
                    cur_t = running_by_target.get(jtid, 0)
                    if is_eval and _is_slow_target(jtid, float(job.get("requested_vram_gb") or 18.0)):
                        if cur_t >= slow_cap:
                            continue
                    elif len(queued_targets) > 1 and cur_t >= per_target_soft_cap:
                        continue
                    _try_dispatch(job)

                # Pass 2: Work-conserving overflow — fill any remaining slots so zero GPUs sit idle,
                # while still preventing ultra-slow targets (e.g. TFR1 ~80m/pred) from locking extra cards
                # when other active targets are running or queued.
                for job in queued:
                    if active_now >= max_c:
                        break
                    if job["job_id"] in dispatched_ids:
                        continue
                    jpayload_p2 = json.loads(job.get("payload_json") or "{}")
                    jkind = jpayload_p2.get("kind")
                    jtid = str(job.get("target_id") or "")
                    if (
                        is_eval_job_kind(jkind)
                        and _is_slow_target(jtid, float(job.get("requested_vram_gb") or 18.0))
                        and running_by_target.get(jtid, 0) >= slow_cap
                        and len(other_active_targets - {jtid}) > 0
                    ):
                        continue
                    _try_dispatch(job)

        return {
            "settled": len(settled),
            "failed": failed,
            "refilled": refilled,
            "dispatched": dispatched,
            "quota": quota,
        }

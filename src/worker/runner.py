"""Never-blocking pure-Python flywheel runner (zero LLM calls on the hot path)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any, Protocol
import uuid

from src.science.generators.local_cdr_evolve import advance_evolution_round
from src.science.scoring.diagnostics import classify_failure_signature, independent_recompute_ipsae_min
from src.core.gc import enforce_disk_quota, settle_batch_artifacts
from src.core.store import FlywheelStore, utc_now
from src.worker.engine_registry import GEN_JOB_KINDS, is_eval_job_kind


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
    rows = store.query_all(
        """
        SELECT c.candidate_id, c.target_id, c.sequence, c.cluster_id, c.parent_backbone_id,
               COUNT(p.prediction_id) AS n_seeds,
               MAX(p.ipsae_min) AS best_ipsae,
               AVG(p.plddt_binder) AS avg_plddt
        FROM candidates c
        JOIN predictions p ON c.candidate_id = p.candidate_id
        WHERE c.arm_id=? AND c.t0_pass=1 AND p.ipsae_min IS NOT NULL
        GROUP BY c.candidate_id
        ORDER BY best_ipsae DESC
        """,
        (arm_id,),
    )
    need_multi = []
    seen_clusters = set()
    for r in rows:
        if int(r["n_seeds"]) >= 3:
            continue
        best_v = float(r["best_ipsae"] or 0.0)
        if best_v <= 0.0 or best_v < float(min_ipsae):
            continue
        cl = r.get("cluster_id") or r["parent_backbone_id"]
        if cl in seen_clusters and len(need_multi) >= top_k:
            continue
        seen_clusters.add(cl)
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

    def reconcile_on_startup(self) -> dict[str, Any]:
        """Re-attach RUNNING jobs after crash/restart by PID + artifact count (immune to clock skew)."""
        running = self.store.query_all("SELECT * FROM gpu_jobs WHERE status='RUNNING' ORDER BY started_at")
        reattached, recovered = 0, 0
        for job in running:
            obs = self.backend.inspect_job(job)
            status = obs.get("status")
            if status == "RUNNING":
                done_cnt = int(obs.get("n_preds_done", job["n_preds_done"]))
                self.store.update_job(job["job_id"], n_preds_done=done_cnt)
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
                    self.store.update_job(
                        job["job_id"],
                        status="FAILED",
                        error_summary=obs.get("error") or "Lost during restart",
                        finished_at=utc_now(),
                    )
        return {"checked": len(running), "reattached": reattached, "recovered": recovered}

    def _settle_one(self, job: dict[str, Any], *, partial: bool = False) -> dict[str, Any]:
        job_id = job["job_id"]
        scratch = self.scratch_root / job_id
        payload = json.loads(job.get("payload_json") or "{}")
        kind = str(payload.get("kind") or "")
        result = self.backend.collect_and_score(job, scratch)

        # Multi-stage generator jobs (RFD4 / BindCraft2 / PPIFlow / ProteinMPNN) emit follow-up jobs
        if isinstance(result, dict) or kind in GEN_JOB_KINDS:
            res_dict = result if isinstance(result, dict) else {"summary": {"produced": 0}, "next_jobs": []}
            tar_p = scratch / "outputs.tar.gz"
            purged = tar_p.stat().st_size if tar_p.is_file() else 0
            if scratch.exists():
                for p in scratch.rglob("*"):
                    if p.is_file():
                        purged += p.stat().st_size
                shutil.rmtree(scratch, ignore_errors=True)
            self.backend.cleanup_remote(job)

            wall_sec = float(res_dict.get("wall_time_sec") or 0.0)
            obs_peak = float(res_dict["peak_vram_mb"]) if res_dict.get("peak_vram_mb") else None
            arm = self.store.query_all("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],))[0]
            new_gpu_h = float(arm["gpu_hours_spent"]) + wall_sec / 3600.0
            self.store.update_arm(job["arm_id"], gpu_hours_spent=round(new_gpu_h, 4))

            from src.rsi.policy import load_strategy_policy

            policy_now = load_strategy_policy(self.store)
            target_shard_min = float(policy_now.get("target_shard_minutes", 25.0))
            enqueued_ids = []
            for nj in res_dict.get("next_jobs") or []:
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
                    self.store.enqueue_job(
                        nj_id,
                        arm_id=job["arm_id"],
                        target_id=job["target_id"],
                        requested_vram_gb=float(sh.get("requested_vram_gb") or nj_vram),
                        n_preds_planned=int(sh.get("n_preds", 1)),
                        payload=sh,
                    )
                    enqueued_ids.append(nj_id)

            summary = dict(res_dict.get("summary") or {})
            self.store.update_job(
                job_id,
                status="RECOVERED" if partial else "SUCCEEDED",
                observed_peak_mb=obs_peak,
                n_preds_done=int(summary.get("produced", 0)),
                finished_at=utc_now(),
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

        tar_p = scratch / "outputs.tar.gz"
        settle_res = settle_batch_artifacts(
            self.store,
            job_id,
            job["target_id"],
            enriched,
            scratch,
            self.assets_root,
            tar_path=tar_p if tar_p.is_file() else None,
            remote_cleanup_fn=lambda: self.backend.cleanup_remote(job),
            min_ipsae_keep=self.config.min_ipsae_keep,
            top_k_keep=self.config.top_k_keep,
        )

        # Update arm progress & GPU accounting
        total_sec = sum(float(r.get("inference_sec") or 0.0) for r in enriched)
        arm = self.store.query_all("SELECT * FROM arms WHERE arm_id=?", (job["arm_id"],))[0]
        new_gpu_h = float(arm["gpu_hours_spent"]) + total_sec / 3600.0
        best_single = max(
            [float(arm["best_single_score"] or 0.0)]
            + [float(r["ipsae_min"] or 0.0) for r in enriched]
        )
        # Recompute 5-seed (or >=3-seed) floor for arm
        floor_rows = self.store.query_all(
            """
            SELECT MIN(p.ipsae_min) AS floor_v, COUNT(*) AS n_s
            FROM predictions p
            JOIN candidates c ON p.candidate_id = c.candidate_id
            WHERE c.arm_id=? AND p.ipsae_min IS NOT NULL
            GROUP BY c.candidate_id
            HAVING n_s >= 3
            ORDER BY floor_v DESC
            LIMIT 1
            """,
            (job["arm_id"],),
        )
        best_floor = float(floor_rows[0]["floor_v"]) if floor_rows else arm["best_floor_score"]

        recipe = json.loads(arm["recipe_json"] or "{}")
        shard_group_id = payload.get("shard_group_id")
        remaining_siblings = 0
        if shard_group_id:
            for sib in self.store.query_all(
                "SELECT job_id, payload_json FROM gpu_jobs WHERE arm_id=? AND job_id != ? AND status IN ('QUEUED','RUNNING')",
                (job["arm_id"], job_id),
            ):
                try:
                    sp = json.loads(sib.get("payload_json") or "{}")
                except json.JSONDecodeError:
                    continue
                if sp.get("shard_group_id") == shard_group_id:
                    remaining_siblings += 1

        is_final_shard = remaining_siblings == 0
        arm_updates: dict[str, Any] = {
            "gpu_hours_spent": round(new_gpu_h, 4),
            "best_single_score": round(best_single, 4),
            "best_floor_score": round(best_floor, 4) if best_floor is not None else None,
        }
        if is_final_shard:
            new_round = int(arm["round_idx"]) + 1
            arm_updates["round_idx"] = new_round
            if arm["engine_mode"] in {"LOCAL_CDR_EVOLVE", "CDR_EVOLUTION"} and payload.get("evolution_round"):
                parents = list(payload.get("parent_records") or [])
                variants_by_cid: dict[str, dict[str, Any]] = {}
                if shard_group_id:
                    # Aggregate all evaluated variants across all shards of this evolution round
                    round_rows = self.store.query_all(
                        """
                        SELECT c.candidate_id, c.sequence, MAX(p.ipsae_min) AS ipsae_min
                        FROM candidates c
                        JOIN predictions p ON c.candidate_id = p.candidate_id
                        WHERE c.arm_id=? AND c.generation_round=? AND p.ipsae_min IS NOT NULL
                        GROUP BY c.candidate_id
                        """,
                        (job["arm_id"], int(payload["evolution_round"])),
                    )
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
                settle_res["evolution"] = recipe["last_evolution"]
            elif recipe.get("max_rounds") is not None and new_round >= int(recipe["max_rounds"]):
                arm_updates["status"] = "CONVERGED"
        else:
            settle_res["shard_pending_siblings"] = remaining_siblings

        self.store.update_arm(job["arm_id"], **arm_updates)
        self.store.update_job(
            job_id,
            status="RECOVERED" if partial else "SUCCEEDED",
            observed_peak_mb=obs_peak,
            n_preds_done=len(enriched),
            finished_at=utc_now(),
        )
        return settle_res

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
        settled, failed, dispatched, refilled = [], [], [], []

        # 1. Inspect running GPU jobs
        running = self.store.query_all("SELECT * FROM gpu_jobs WHERE status='RUNNING'")
        occupied: set[tuple[str, int]] = set()
        for job in running:
            obs = self.backend.inspect_job(job)
            st = obs.get("status")
            if st == "SUCCEEDED":
                settled.append(self._settle_one(job))
            elif st == "FAILED":
                done_cnt = int(obs.get("n_preds_done", 0))
                if done_cnt > 0:
                    settled.append(self._settle_one(job, partial=True))
                else:
                    try:
                        self.backend.cleanup_remote(job)
                    except Exception:
                        pass
                    err_text = str(obs.get("error") or "FAILED")
                    payload_obj = json.loads(job.get("payload_json") or "{}")
                    retries = int(payload_obj.get("retry_count") or 0)
                    if (
                        payload_obj.get("kind") == "ESMFOLD2_SCORE"
                        and retries < 1
                        and ("memory" in err_text.lower() or "cuda" in err_text.lower())
                    ):
                        payload_obj["retry_count"] = retries + 1
                        payload_obj.pop("cluster_plan", None)
                        payload_obj.pop("stage_meta", None)
                        self.store.update_job(
                            job["job_id"],
                            status="QUEUED",
                            host=None,
                            gpu_index=None,
                            pid=None,
                            remote_workdir=None,
                            error_summary=err_text,
                            payload_json=json.dumps(payload_obj, ensure_ascii=False),
                        )
                    else:
                        self.store.update_job(
                            job["job_id"], status="FAILED", error_summary=err_text, finished_at=utc_now()
                        )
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
                self.store.update_job(job["job_id"], n_preds_done=int(obs.get("n_preds_done", job["n_preds_done"])))
                if job.get("host") is not None and job.get("gpu_index") is not None:
                    occupied.add((str(job["host"]), int(job["gpu_index"])))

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
                for j in self.store.query_all("SELECT arm_id FROM gpu_jobs WHERE status IN ('QUEUED','RUNNING')")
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
                    cids = [p["candidate_id"] for p in promo]
                    promo_spec = {
                        "kind": "STABILITY_5SEED",
                        "environment": "env_esmfold2_full",
                        "candidate_ids": cids,
                        "candidates": cids,
                        "seeds": [43, 44, 45, 46],
                        "n_preds": len(promo) * 4,
                    }
                    avg_sec = estimate_target_inference_sec(self.store, str(arm["target_id"]), vram_gb)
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

        # 4. Dispatch QUEUED jobs onto eligible unoccupied GPUs with work-conserving gen:eval slot balancing
        if not dry_run and not disk_hold:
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

            def _try_dispatch(job: dict[str, Any]) -> bool:
                nonlocal active_now, running_gen, running_eval
                jpayload = json.loads(job.get("payload_json") or "{}")
                gpu = self._select_gpu(
                    gpus,
                    occupied,
                    float(job["requested_vram_gb"]),
                    required_env=jpayload.get("environment"),
                )
                if gpu is None:
                    return False
                try:
                    launch = self.backend.dispatch_job(job, gpu)
                except Exception as exc:
                    self.store.update_job(
                        job["job_id"],
                        error_summary=str(exc)[:300],
                    )
                    return False
                if launch.get("status") == "RUNNING":
                    host = str(gpu["host"])
                    gidx = int(gpu["gpu_index"])
                    update_fields: dict[str, Any] = {
                        "status": "RUNNING",
                        "host": host,
                        "gpu_index": gidx,
                        "pid": launch.get("pid"),
                        "remote_workdir": launch.get("remote_workdir"),
                        "started_at": utc_now(),
                    }
                    if launch.get("payload_json") is not None:
                        update_fields["payload_json"] = launch["payload_json"]
                    self.store.update_job(job["job_id"], **update_fields)
                    occupied.add((host, gidx))
                    active_now += 1
                    if is_eval_job_kind(jpayload.get("kind")):
                        running_eval += 1
                    else:
                        running_gen += 1
                    dispatched_ids.add(job["job_id"])
                    dispatched.append({"job_id": job["job_id"], "host": host, "gpu_index": gidx})
                    return True
                if launch.get("status") == "FAILED":
                    self.store.update_job(
                        job["job_id"],
                        status="FAILED",
                        error_summary=launch.get("error") or "DISPATCH_FAILED",
                        finished_at=utc_now(),
                        **({"payload_json": launch["payload_json"]} if launch.get("payload_json") is not None else {}),
                    )
                elif launch.get("status") == "BLOCKED" and launch.get("payload_json") is not None:
                    self.store.update_job(
                        job["job_id"],
                        error_summary=launch.get("error") or launch.get("status"),
                        payload_json=launch["payload_json"],
                    )
                return False

            # Pass 1: Respect dynamic gen:eval slot quota so neither generation nor referee evaluation starves
            for job in queued:
                if active_now >= max_c:
                    break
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

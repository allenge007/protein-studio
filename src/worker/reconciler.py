"""Startup crash reconciliation, shard-group barrier finalization, arm convergence, and pending cleanup replay."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

from src.core.store import FlywheelStore, utc_now
from src.worker.engine_registry import is_eval_job_kind
from src.worker.sharding import (
    _TERMINAL_GEN_STAGES,
    _build_cleanup_snapshot,
    _is_job_settlement_superseded,
    _job_attempt_matches,
    _parse_iso_epoch,
    _parse_recipe,
    _validate_cleanup_job_doc,
)


class FlywheelReconcilerMixin:
    """Mixin for FlywheelRunner handling startup recovery, shard barriers, arm reconciliation, and cleanup replay."""

    store: FlywheelStore
    backend: Any
    config: Any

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


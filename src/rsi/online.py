"""L3a zero-token online RSI: telemetry, VRAM self-calibration, MAP-Elites UCB1, convergence, Horon ACE feedback."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from typing import Any

from src.core.gc import dir_bytes
from src.core.store import FlywheelStore, utc_now
from src.memory.hooks import evaluate_policy_triggers, process_sensor_event, reset_sensors
from src.rsi.policy import apply_or_stage_policy_shift, load_strategy_policy
from src.worker.engine_registry import compute_engine_scorecards, is_eval_job_kind, normalize_engine_mode


def _shannon_entropy(labels: list[str]) -> float:
    if not labels:
        return 0.0
    counts = Counter(labels)
    total = len(labels)
    return float(-sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0))


def collect_telemetry_snapshot(
    store: FlywheelStore,
    *,
    root_dir: Path,
    cluster_stats: dict[str, Any] | None = None,
    limiter_snapshot: dict[str, Any] | None = None,
    memory_stats: dict[str, Any] | None = None,
    window_hours: float = 2.0,
    tokens_total: int = 0,
    db_write_p99_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute multi-dimensional numerical RSI feedback signals and append a telemetry_snapshots row."""
    now = datetime.now(timezone.utc)
    start = (now - timedelta(hours=window_hours)).isoformat()
    end = now.isoformat()

    preds = store.query_all("SELECT inference_sec, ipsae_min FROM predictions WHERE created_at >= ?", (start,))
    useful_gpu_h = sum(float(p["inference_sec"] or 0.0) for p in preds) / 3600.0
    valid_evals = len(preds)

    cstats = cluster_stats or {}
    avail_gpu_h = float(cstats.get("available_gpu_hours", max(useful_gpu_h, 1.0)))
    gpu_useful_ratio = min(1.0, useful_gpu_h / max(1e-6, avail_gpu_h)) if preds else 0.0
    starve_sec = float(cstats.get("queue_starve_sec", 0.0))

    good_cands = store.query_all(
        """
        SELECT c.target_id, c.seq_sha256,
               MAX(NULLIF(c.cluster_id, '')) AS cluster_id,
               MAX(p.ipsae_min) AS best
        FROM candidates c
        JOIN predictions p ON c.candidate_id = p.candidate_id
        WHERE c.t0_pass=1 AND p.ipsae_min >= 0.45
        GROUP BY c.target_id, c.seq_sha256
        """
    )
    assigned_clusters = [f"{r['target_id']}:{r['cluster_id']}" for r in good_cands if r.get("cluster_id")]
    unclustered_cnt = len(good_cands) - len(assigned_clusters)
    cluster_cov = round(len(assigned_clusters) / len(good_cands), 4) if good_cands else 1.0
    div_entropy = round(_shannon_entropy(assigned_clusters), 4) if assigned_clusters else 0.0
    disk_gb = round(dir_bytes(Path(root_dir)) / (1024 ** 3), 4)
    eff_tokens = int(tokens_total) if int(tokens_total) > 0 else store.director_tokens_since(start)
    tokens_per_eval = round(eff_tokens / max(1, valid_evals), 2)

    snap = {
        "window_start": start,
        "window_end": end,
        "gpu_useful_ratio": round(gpu_useful_ratio, 4),
        "queue_starve_sec": round(starve_sec, 2),
        "tokens_total": eff_tokens,
        "valid_eval_count": valid_evals,
        "tokens_per_eval": tokens_per_eval,
        "disk_used_gb": disk_gb,
        "db_write_p99_ms": round(float(db_write_p99_ms), 3),
        "notes": {
            "scaffold_diversity_entropy": div_entropy,
            "good_candidate_count": len(good_cands),
            "cluster_coverage_ratio": cluster_cov,
            "unclustered_good_count": unclustered_cnt,
            "limiter": limiter_snapshot or {},
            "memory": memory_stats or {},
        },
    }
    snap["snap_id"] = store.record_telemetry(snap)
    return snap


def calibrate_vram_budgets(
    store: FlywheelStore,
    *,
    min_samples: int = 3,
    margin_gb: float = 1.5,
    max_24g_card_cap_gb: float = 22.5,
) -> list[dict[str, Any]]:
    """Update per-target requested VRAM from empirical observed peak GPU usage (ceil to 0.5 GB).

    Targets empirically proven to execute within a 24 GB GPU (max_peak_gb <= 23.5 GB) are
    capped at ``max_24g_card_cap_gb`` (default 22.5 GB) so headroom rounding never locks them
    out of 24 GB fleet GPUs onto slow/elastic high-VRAM queues.
    """
    changes = []
    targets = store.query_all("SELECT target_id, calibrated_vram_gb FROM targets")
    for t in targets:
        tid = t["target_id"]
        rows = store.query_all(
            """
            SELECT p.peak_vram_mb FROM predictions p
            JOIN candidates c ON p.candidate_id = c.candidate_id
            WHERE c.target_id=? AND p.peak_vram_mb IS NOT NULL AND p.peak_vram_mb > 0
            ORDER BY p.created_at DESC
            LIMIT 10
            """,
            (tid,),
        )
        if len(rows) < min_samples:
            continue
        max_peak_gb = max(float(r["peak_vram_mb"]) for r in rows) / 1024.0
        calibrated = math.ceil((max_peak_gb + margin_gb) * 2.0) / 2.0
        if max_peak_gb <= 23.5:
            calibrated = min(calibrated, float(max_24g_card_cap_gb))
        old = float(t["calibrated_vram_gb"] or 0.0)
        if abs(calibrated - old) >= 0.5:
            with store.transaction() as db:
                db.execute(
                    "UPDATE targets SET calibrated_vram_gb=?, updated_at=? WHERE target_id=?",
                    (calibrated, utc_now(), tid),
                )
            store.record_rsi_event(
                layer="L3A_ONLINE",
                target_id=tid,
                trigger_metric="vram_headroom_gb",
                before={"calibrated_vram_gb": old},
                after={"calibrated_vram_gb": calibrated, "max_observed_peak_gb": round(max_peak_gb, 2)},
                verification_status="APPLIED",
            )
            changes.append({"target_id": tid, "before_gb": old, "after_gb": calibrated})
    return changes


def reallocate_ucb_priorities(
    store: FlywheelStore,
    *,
    explore_share: float | None = None,
    ucb_c: float | None = None,
    cluster_cap_frac: float | None = None,
    engine_weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Allocate exploration + multi-engine weighted UCB priority normalized by natural control."""
    policy = load_strategy_policy(store)
    eff_explore = float(policy["explore_share"] if explore_share is None else explore_share)
    eff_ucb_c = float(policy["ucb_c"] if ucb_c is None else ucb_c)
    eff_cap = float(policy["cluster_cap_frac"] if cluster_cap_frac is None else cluster_cap_frac)
    eff_weights = dict(policy.get("engine_weights") or {})
    if engine_weights:
        eff_weights.update({normalize_engine_mode(k): float(v) for k, v in engine_weights.items()})

    arms = store.query_all(
        """
        SELECT a.*, t.ctrl_ipsae_min
        FROM arms a
        JOIN targets t ON a.target_id = t.target_id
        WHERE a.status='ACTIVE'
        """
    )
    if not arms:
        return []
    total_pulls = max(1, sum(max(1, int(a["round_idx"])) for a in arms))
    updates = []

    for arm in arms:
        ctrl = float(arm["ctrl_ipsae_min"] or 0.50)
        best_metric = float(arm["best_floor_score"] if arm["best_floor_score"] is not None else (arm["best_single_score"] or 0.0))
        norm_gain = (best_metric / max(0.10, ctrl)) / max(0.25, float(arm["gpu_hours_spent"] or 0.25))
        pulls = max(1, int(arm["round_idx"]))
        explore_term = eff_ucb_c * math.sqrt(math.log(total_pulls + 1.0) / pulls)

        cl_rows = store.query_all(
            """
            SELECT cl, COUNT(*) AS cnt FROM (
                SELECT c.seq_sha256, MAX(NULLIF(c.cluster_id, '')) AS cl
                FROM candidates c
                JOIN predictions p ON c.candidate_id = p.candidate_id
                WHERE c.target_id=? AND c.t0_pass=1 AND p.ipsae_min >= 0.45
                GROUP BY c.seq_sha256
            )
            WHERE cl IS NOT NULL AND cl != ''
            GROUP BY cl
            """,
            (arm["target_id"],),
        )
        total_good = sum(int(r["cnt"]) for r in cl_rows)
        max_cluster_frac = (max((int(r["cnt"]) for r in cl_rows), default=0) / total_good) if total_good > 0 else 0.0
        norm_mode = normalize_engine_mode(arm["engine_mode"])
        is_explore_engine = norm_mode in {"BREADTH_DE_NOVO", "BINDCRAFT2_DESIGN", "PPIFLOW_GEN"}
        div_adj = 1.25 if (is_explore_engine and max_cluster_frac > eff_cap) else 1.0
        eng_weight = float(eff_weights.get(norm_mode, 1.0))

        raw_ucb = (eff_explore if norm_mode == "BREADTH_DE_NOVO" else (1.0 - eff_explore)) * norm_gain + explore_term
        new_prio = round(max(0.05, raw_ucb * div_adj * eng_weight), 4)
        old_prio = float(arm["priority_ucb"])
        if abs(new_prio - old_prio) >= 0.05:
            store.update_arm(arm["arm_id"], priority_ucb=new_prio)
            updates.append({"arm_id": arm["arm_id"], "old": old_prio, "new": new_prio})
    return updates


def detect_and_retire_converged_arms(
    store: FlywheelStore,
    *,
    noise_band: float = 0.008,
    stagnant_limit: int = 2,
    memory_store: Any | None = None,
) -> list[str]:
    """Mark ACTIVE refinement arms CONVERGED after stagnant rounds and retire exhausted BREADTH_DE_NOVO arms."""
    retired = []
    # Also check BREADTH_DE_NOVO arms that hit max_rounds, consecutive empty rounds, or drained generation_halted
    breadth_arms = store.query_all("SELECT * FROM arms WHERE status='ACTIVE' AND engine_mode='BREADTH_DE_NOVO'")
    for b_arm in breadth_arms:
        try:
            recipe = json.loads(b_arm.get("recipe_json") or "{}")
        except json.JSONDecodeError:
            recipe = {}
        max_rounds = recipe.get("max_rounds")
        max_empty = int(recipe.get("max_consecutive_empty_rounds", 2))
        should_retire = False
        reason = ""
        if max_rounds is not None and int(b_arm["round_idx"]) >= int(max_rounds):
            should_retire = True
            reason = "MAX_ROUNDS_REACHED"
        elif int(b_arm.get("stagnant_rounds") or 0) >= max_empty:
            should_retire = True
            reason = "CONSECUTIVE_EMPTY_ROUNDS"
        elif recipe.get("generation_halted"):
            active_j = store.query_all(
                "SELECT 1 FROM gpu_jobs WHERE arm_id=? AND status IN ('QUEUED','DISPATCHING','RUNNING') LIMIT 1",
                (b_arm["arm_id"],),
            )
            if not active_j:
                should_retire = True
                reason = "DRAINED_AFTER_GENERATION_HALT"
        if should_retire:
            recipe.setdefault("converged_reason", reason)
            committed_retire = False
            with store.transaction() as db:
                if reason == "DRAINED_AFTER_GENERATION_HALT":
                    active_now = db.execute(
                        "SELECT 1 FROM gpu_jobs WHERE arm_id=? AND status IN ('QUEUED','DISPATCHING','RUNNING') LIMIT 1",
                        (b_arm["arm_id"],),
                    ).fetchone()
                    if active_now is not None:
                        continue
                cur_arm = db.execute("SELECT status FROM arms WHERE arm_id=?", (b_arm["arm_id"],)).fetchone()
                if cur_arm is None or cur_arm["status"] != "ACTIVE":
                    continue
                store.update_arm_locked(
                    db,
                    b_arm["arm_id"],
                    status="CONVERGED",
                    recipe_json=json.dumps(recipe, ensure_ascii=False),
                )
                store.record_rsi_event(
                    layer="L3A_ONLINE",
                    target_id=b_arm["target_id"],
                    trigger_metric="breadth_arm_exhausted",
                    before={"arm_id": b_arm["arm_id"], "status": "ACTIVE", "round_idx": b_arm["round_idx"]},
                    after={"arm_id": b_arm["arm_id"], "status": "CONVERGED", "reason": reason},
                    verification_status="APPLIED",
                    db=db,
                )
                committed_retire = True
            if committed_retire:
                retired.append(str(b_arm["arm_id"]))

    arms = store.query_all("SELECT * FROM arms WHERE status='ACTIVE' AND engine_mode != 'BREADTH_DE_NOVO'")
    for arm in arms:
        prev_record = store.get_flag(f"arm_prev_floor:{arm['arm_id']}")
        cur_floor = arm["best_floor_score"] if arm["best_floor_score"] is not None else arm["best_single_score"]
        if cur_floor is None:
            continue
        cur_floor = float(cur_floor)
        round_idx = int(arm["round_idx"])
        if prev_record is None:
            store.set_flag(f"arm_prev_floor:{arm['arm_id']}", {"floor": cur_floor, "round": round_idx})
            continue
        if round_idx <= int(prev_record["round"]):
            continue
        delta = cur_floor - float(prev_record["floor"])
        stagnant = int(arm["stagnant_rounds"]) + 1 if delta <= noise_band else 0
        next_flag = {"floor": max(cur_floor, float(prev_record["floor"])), "round": round_idx}

        committed_tx = False
        did_retire = stagnant >= stagnant_limit
        with store.transaction() as db:
            cur_arm = db.execute("SELECT status FROM arms WHERE arm_id=?", (arm["arm_id"],)).fetchone()
            if cur_arm is None or cur_arm["status"] != "ACTIVE":
                continue
            store.set_flag_locked(db, f"arm_prev_floor:{arm['arm_id']}", next_flag)
            if did_retire:
                store.update_arm_locked(db, arm["arm_id"], status="CONVERGED", stagnant_rounds=stagnant)
                store.record_rsi_event(
                    layer="L3A_ONLINE",
                    target_id=arm["target_id"],
                    trigger_metric="delta_floor_per_gpu_hr",
                    before={"arm_id": arm["arm_id"], "status": "ACTIVE", "floor": prev_record["floor"]},
                    after={"arm_id": arm["arm_id"], "status": "CONVERGED", "floor": cur_floor, "delta": round(delta, 4)},
                    verification_status="APPLIED",
                    db=db,
                )
            else:
                store.update_arm_locked(db, arm["arm_id"], stagnant_rounds=stagnant)
            committed_tx = True

        # Feed ACE empirical outcome back to any linked Horon recipe concept after DB commit
        if committed_tx and memory_store is not None:
            recipe = json.loads(arm.get("recipe_json") or "{}")
            linked_concept = recipe.get("memory_concept")
            if not linked_concept:
                mode = str(arm["engine_mode"])
                if mode == "PARTIAL_DIFFUSION":
                    linked_concept = "recipe_rfd4_partial_diffusion"
                elif mode in {"LOCAL_CDR_EVOLVE", "CDR_EVOLUTION"}:
                    linked_concept = "recipe_local_cdr_evolve"
            if linked_concept:
                memory_store.record_evidence_outcome(
                    linked_concept,
                    helped=delta > noise_band,
                    evidence_patch={
                        "last_arm_id": arm["arm_id"],
                        "last_target_id": arm["target_id"],
                        "last_delta_floor": round(delta, 4),
                    },
                )

        if committed_tx and did_retire:
            retired.append(arm["arm_id"])
    return retired


def _emit_horon_rsi_signals(
    store: FlywheelStore,
    memory_store: Any,
    *,
    retired_arms: list[str],
) -> dict[str, Any]:
    """Feed physiological flywheel signals into Horon sensors and fire policy trigger circuits."""
    lit_sensors: list[dict[str, Any]] = []
    fired_triggers: list[dict[str, Any]] = []

    queued = store.query_all("SELECT payload_json FROM gpu_jobs WHERE status='QUEUED'")
    eval_q = sum(1 for j in queued if is_eval_job_kind(json.loads(j.get("payload_json") or "{}").get("kind")))
    gen_q = len(queued) - eval_q
    active_arms = store.query_all("SELECT arm_id, target_id, engine_mode FROM arms WHERE status='ACTIVE'")

    tick_signals: list[str] = []
    if eval_q >= max(4, 3 * max(1, gen_q)):
        tick_signals.append("eval_backlog_high")
    elif eval_q == 0 and active_arms:
        tick_signals.append("gen_starvation")

    # Feed Director / exploration efficiency RSI signals into Horon sensors
    from src.director.autopilot import compute_director_rsi_feedback

    director_rsi = compute_director_rsi_feedback(store, memory_store)
    tick_signals.extend(director_rsi.get("horon_signals") or [])
    if tick_signals:
        lit_sensors.extend(
            process_sensor_event(memory_store, "rsi_tick", " ".join(tick_signals), use_jev=False)
        )

    # Emit arm_stagnant events for newly converged arms
    stagnant_targets: list[str] = []
    for arm_id in retired_arms:
        arows = store.query_all("SELECT target_id, engine_mode FROM arms WHERE arm_id=?", (arm_id,))
        if arows:
            tid = str(arows[0]["target_id"])
            stagnant_targets.append(tid)
            lit_sensors.extend(
                process_sensor_event(
                    memory_store,
                    "arm_stagnant",
                    f"{tid} {arm_id} {arows[0]['engine_mode']} CONVERGED CEILING",
                    use_jev=False,
                )
            )

    # Check per-target failure signature bursts over last 12 candidates
    burst_target: str | None = None
    for trow in store.query_all("SELECT target_id FROM targets"):
        tid = str(trow["target_id"])
        recent = store.query_all(
            "SELECT diagnostic_sig FROM candidates WHERE target_id=? AND diagnostic_sig IS NOT NULL ORDER BY created_at DESC LIMIT 12",
            (tid,),
        )
        if len(recent) >= 6:
            bad = [str(r["diagnostic_sig"]) for r in recent if str(r["diagnostic_sig"]) in {"NO_CONTACT", "INTERFACE_SLIP"}]
            if len(bad) / len(recent) >= 0.45:
                burst_target = tid
                lit_sensors.extend(
                    process_sensor_event(
                        memory_store,
                        "failure_burst",
                        f"{tid} {bad[0]} rate={len(bad)}/{len(recent)}",
                        use_jev=False,
                    )
                )
                break

    def _apply_trigger_policy(action_type: str, payload: dict[str, Any], _ctx: dict[str, Any]) -> dict[str, Any]:
        cur = load_strategy_policy(store)
        if action_type == "ADJUST_GEN_EVAL_RATIO":
            delta = float(payload.get("delta_gen_ratio", 0.0))
            lo = float(payload.get("min_ratio", 0.20))
            hi = float(payload.get("max_ratio", 0.70))
            next_r = round(max(lo, min(hi, float(cur["gen_eval_slot_ratio"]) + delta)), 3)
            return apply_or_stage_policy_shift(
                store,
                {"gen_eval_slot_ratio": next_r},
                memory_store=memory_store,
                rationale=f"Horon reflex circuit adjusted gen_eval_slot_ratio ({cur['gen_eval_slot_ratio']} -> {next_r})",
                trigger_metric="horon_gen_eval_balance",
                require_approval=False,
            )
        if action_type == "PROMOTE_EXPLORE_SHARE":
            delta = float(payload.get("delta_explore_share", 0.05))
            next_e = round(max(0.15, min(0.50, float(cur["explore_share"]) + delta)), 3)
            return apply_or_stage_policy_shift(
                store,
                {"explore_share": next_e},
                memory_store=memory_store,
                rationale=f"Horon reflex circuit promoted explore_share ({cur['explore_share']} -> {next_e})",
                trigger_metric="horon_diversity_explore",
                require_approval=False,
            )
        return {"changed": False}

    ctx = {
        "eval_queued": eval_q,
        "gen_queued": gen_q,
        "target_id": burst_target or (stagnant_targets[0] if stagnant_targets else None),
        "retired_arms": retired_arms,
    }
    fired_triggers = evaluate_policy_triggers(
        memory_store,
        ctx,
        policy_adjust_fn=_apply_trigger_policy,
    )
    reset_sensors(memory_store, lifespan="turn")
    return {"lit_sensors": lit_sensors, "fired_triggers": fired_triggers}


def run_online_rsi_cycle(
    store: FlywheelStore,
    *,
    root_dir: Path,
    cluster_stats: dict[str, Any] | None = None,
    limiter_snapshot: dict[str, Any] | None = None,
    memory_store: Any | None = None,
    tokens_total: int = 0,
    db_write_p99_ms: float = 0.0,
) -> dict[str, Any]:
    """Execute one 0-token online RSI cycle + Horon neuro-symbolic reflex circuit evaluation."""
    policy = load_strategy_policy(store)
    vram_changes = calibrate_vram_budgets(store)
    retired_arms = detect_and_retire_converged_arms(
        store,
        noise_band=float(policy["noise_band"]),
        stagnant_limit=int(policy["stagnant_limit"]),
        memory_store=memory_store,
    )
    horon_reflex = (
        _emit_horon_rsi_signals(store, memory_store, retired_arms=retired_arms)
        if memory_store is not None
        else {"lit_sensors": [], "fired_triggers": []}
    )
    ucb_changes = reallocate_ucb_priorities(store)
    scorecards = compute_engine_scorecards(store)
    from src.director.autopilot import compute_director_rsi_feedback

    director_rsi = compute_director_rsi_feedback(store, memory_store)
    mem_stats = memory_store.overview()["counts"] if memory_store is not None else {}
    snap = collect_telemetry_snapshot(
        store,
        root_dir=root_dir,
        cluster_stats=cluster_stats,
        limiter_snapshot=limiter_snapshot,
        memory_stats={
            **mem_stats,
            "director_rsi": {
                "alerts": director_rsi["alerts"],
                **director_rsi["turn_efficiency"],
            },
        },
        tokens_total=tokens_total,
        db_write_p99_ms=db_write_p99_ms,
    )
    return {
        "telemetry_snap_id": snap["snap_id"],
        "vram_changes": vram_changes,
        "retired_arms": retired_arms,
        "ucb_changes": ucb_changes,
        "strategy_policy": load_strategy_policy(store),
        "horon_reflex": horon_reflex,
        "director_rsi": director_rsi,
        "engine_scorecards": scorecards,
        "disk_used_gb": snap["disk_used_gb"],
        "memory_stats": mem_stats,
    }

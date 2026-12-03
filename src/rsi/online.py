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
        SELECT c.candidate_id, c.cluster_id, c.target_id, MAX(p.ipsae_min) AS best
        FROM candidates c
        JOIN predictions p ON c.candidate_id = p.candidate_id
        WHERE p.ipsae_min >= 0.45
        GROUP BY c.candidate_id
        """
    )
    clusters = [f"{r['target_id']}:{r['cluster_id'] or r['candidate_id']}" for r in good_cands]
    div_entropy = round(_shannon_entropy(clusters), 4)
    disk_gb = round(dir_bytes(Path(root_dir)) / (1024 ** 3), 4)
    tokens_per_eval = round(tokens_total / max(1, valid_evals), 2)

    snap = {
        "window_start": start,
        "window_end": end,
        "gpu_useful_ratio": round(gpu_useful_ratio, 4),
        "queue_starve_sec": round(starve_sec, 2),
        "tokens_total": int(tokens_total),
        "valid_eval_count": valid_evals,
        "tokens_per_eval": tokens_per_eval,
        "disk_used_gb": disk_gb,
        "db_write_p99_ms": round(float(db_write_p99_ms), 3),
        "notes": {
            "scaffold_diversity_entropy": div_entropy,
            "good_candidate_count": len(good_cands),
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
) -> list[dict[str, Any]]:
    """Update per-target requested VRAM from empirical observed peak GPU usage (ceil to 0.5 GB)."""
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
    explore_share: float = 0.20,
    ucb_c: float = 0.8,
    cluster_cap_frac: float = 0.40,
) -> list[dict[str, Any]]:
    """Allocate 20% baseline exploration + 80% UCB priority normalized by natural control."""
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
        explore_term = ucb_c * math.sqrt(math.log(total_pulls + 1.0) / pulls)

        cl_rows = store.query_all(
            """
            SELECT c.cluster_id, COUNT(*) AS cnt FROM candidates c
            JOIN predictions p ON c.candidate_id = p.candidate_id
            WHERE c.target_id=? AND p.ipsae_min >= 0.45
            GROUP BY c.cluster_id
            """,
            (arm["target_id"],),
        )
        total_good = sum(int(r["cnt"]) for r in cl_rows)
        max_cluster_frac = (max((int(r["cnt"]) for r in cl_rows), default=0) / total_good) if total_good > 0 else 0.0
        div_adj = 1.25 if (arm["engine_mode"] == "BREADTH_DE_NOVO" and max_cluster_frac > cluster_cap_frac) else 1.0

        raw_ucb = (explore_share if arm["engine_mode"] == "BREADTH_DE_NOVO" else (1.0 - explore_share)) * norm_gain + explore_term
        new_prio = round(raw_ucb * div_adj, 4)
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
    """Mark ACTIVE refinement arms CONVERGED after two rounds with floor gain <= noise band and feed Horon ACE counters."""
    retired = []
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
        store.set_flag(f"arm_prev_floor:{arm['arm_id']}", {"floor": max(cur_floor, float(prev_record["floor"])), "round": round_idx})

        # Feed ACE empirical outcome back to any linked Horon recipe concept
        if memory_store is not None:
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

        if stagnant >= stagnant_limit:
            store.update_arm(arm["arm_id"], status="CONVERGED", stagnant_rounds=stagnant)
            store.record_rsi_event(
                layer="L3A_ONLINE",
                target_id=arm["target_id"],
                trigger_metric="delta_floor_per_gpu_hr",
                before={"arm_id": arm["arm_id"], "status": "ACTIVE", "floor": prev_record["floor"]},
                after={"arm_id": arm["arm_id"], "status": "CONVERGED", "floor": cur_floor, "delta": round(delta, 4)},
                verification_status="APPLIED",
            )
            retired.append(arm["arm_id"])
        else:
            store.update_arm(arm["arm_id"], stagnant_rounds=stagnant)
    return retired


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
    """Execute one 0-token online RSI optimization cycle."""
    vram_changes = calibrate_vram_budgets(store)
    retired_arms = detect_and_retire_converged_arms(store, memory_store=memory_store)
    ucb_changes = reallocate_ucb_priorities(store)
    mem_stats = memory_store.overview()["counts"] if memory_store is not None else {}
    snap = collect_telemetry_snapshot(
        store,
        root_dir=root_dir,
        cluster_stats=cluster_stats,
        limiter_snapshot=limiter_snapshot,
        memory_stats=mem_stats,
        tokens_total=tokens_total,
        db_write_p99_ms=db_write_p99_ms,
    )
    return {
        "telemetry_snap_id": snap["snap_id"],
        "vram_changes": vram_changes,
        "retired_arms": retired_arms,
        "ucb_changes": ucb_changes,
        "disk_used_gb": snap["disk_used_gb"],
        "memory_stats": mem_stats,
    }

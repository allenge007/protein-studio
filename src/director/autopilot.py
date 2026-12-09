"""Event-driven Research Director autopilot: 0-Token watermark gate, hard budget rails, and single-flight Pi turns."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
from typing import Any, Callable
import uuid

from src.compute.hub_client import ComputeHubClient
from src.core.config import load_local_settings
from src.core.store import FlywheelStore, utc_now
from src.memory import MemoryStore
from src.rsi.policy import load_strategy_policy
from src.wiki.vault import ensure_vault_initialized, list_vault_notes
from src.worker.engine_registry import compute_engine_scorecards

WATERMARK_FLAG_KEY = "director_watermark"
RSI_BACKOFF_MINUTES = 15.0


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _resolve_pi_binary(configured: str = "pi") -> str | None:
    cand = str(configured or "pi").strip() or "pi"
    found = shutil.which(cand)
    if found:
        return found
    for fallback in (Path.home() / ".local/bin/pi", Path.home() / ".pi/agent/bin/pi"):
        if fallback.is_file():
            return str(fallback)
    return None


def probe_free_eligible_gpus(project_root: Path, *, min_vram_gb: float = 17.0) -> int:
    """Best-effort 0-Token check of free/partial eligible GPUs on compute-hub."""
    try:
        cfg = load_local_settings(project_root)
        client = ComputeHubClient(
            cfg["compute_hub_url"],
            token_file=cfg.get("compute_hub_token_file") or None,
            timeout=3.5,
        )
        gpus: list[dict[str, Any]] = []
        try:
            res = client.list_gpus(min_vram_gb=min_vram_gb, refresh=False)
            gpus = res.get("gpus", []) if isinstance(res, dict) else (res if isinstance(res, list) else [])
        except Exception:
            gpus = []
        if not gpus:
            # Fallback to static RTAI pool if an elastic pool probe transiently times out
            try:
                res_rtai = client.list_gpus(min_vram_gb=min_vram_gb, provider_id="rtai", refresh=False)
                gpus = (
                    res_rtai.get("gpus", [])
                    if isinstance(res_rtai, dict)
                    else (res_rtai if isinstance(res_rtai, list) else [])
                )
            except Exception:
                gpus = []
        cnt = 0
        for g in gpus:
            if not isinstance(g, dict):
                continue
            if g.get("eligible") is False or g.get("disk_hold"):
                continue
            status = str(g.get("status") or "").upper()
            avail = float(g.get("available_vram_gb") or g.get("free_vram_gb") or 0.0)
            if status in {"FREE", "PARTIAL"} and avail >= min_vram_gb:
                cnt += 1
        return cnt
    except Exception:
        return 0


def probe_ready_envs(project_root: Path) -> list[str]:
    """Return sorted list of compute-hub env_ids that currently have >=1 READY or validated non-DEGRADED node."""
    try:
        cfg = load_local_settings(project_root)
        client = ComputeHubClient(
            cfg["compute_hub_url"],
            token_file=cfg.get("compute_hub_token_file") or None,
            timeout=5.0,
        )
        envs = client.list_envs()
        now_m = time.time()
        ready: set[str] = set()
        degraded_nodes: dict[str, set[str]] = {}
        for h in (envs.get("health") or []):
            if not isinstance(h, dict) or not h.get("env_id"):
                continue
            eid = str(h["env_id"])
            exp = h.get("expires_at")
            if exp is not None and float(exp) <= now_m:
                continue
            st = str(h.get("status") or "").upper()
            rk = str(h.get("runtime_key") or "")
            if st == "READY":
                ready.add(eid)
            elif st == "DEGRADED" and rk:
                degraded_nodes.setdefault(eid, set()).add(rk)
        for spec in (envs.get("environments") or []):
            if not isinstance(spec, dict) or not spec.get("env_id"):
                continue
            eid = str(spec["env_id"])
            if eid in ready:
                continue
            providers_map = spec.get("providers") or {}
            if not isinstance(providers_map, dict):
                continue
            deg = degraded_nodes.get(eid) or set()
            for pmap in providers_map.values():
                if not isinstance(pmap, dict):
                    continue
                vnodes = [str(n) for n in (pmap.get("validated_nodes") or []) if str(n)]
                if any(n not in deg for n in vnodes):
                    ready.add(eid)
                    break
        return sorted(ready)
    except Exception:
        return []


@contextmanager
def _director_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        yield False
        return
    try:
        fp.seek(0)
        fp.truncate()
        fp.write(f"{utc_now()}\n")
        fp.flush()
        yield True
    finally:
        try:
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
        finally:
            fp.close()


def _reap_stale_running(store: FlywheelStore, timeout_sec: int) -> None:
    stats = store.director_stats_24h()
    running = stats.get("running_run")
    if not running:
        return
    started = _parse_iso(running.get("started_at"))
    if started is None:
        return
    age = (datetime.now(timezone.utc) - started).total_seconds()
    if age > max(120, int(timeout_sec) + 120):
        store.finish_director_run(
            str(running["run_id"]),
            status="TIMEOUT",
            conclusion="Stale RUNNING director turn reaped after exceeding wall-clock timeout",
            duration_sec=age,
            exit_code=-1,
        )


def compute_director_rsi_feedback(
    store: FlywheelStore,
    mem: MemoryStore | None = None,
) -> dict[str, Any]:
    """Deterministic 0-Token RSI audit of exploration redundancy, target marginal ROI, and Director token efficiency."""
    policy = load_strategy_policy(store)
    default_max_rounds = int(policy.get("default_arm_max_rounds", 4))
    targets = store.query_all(
        "SELECT target_id, molecule_type, ctrl_ipsae_min, calibrated_vram_gb FROM targets ORDER BY target_id"
    )
    target_stats: list[dict[str, Any]] = []
    overchurned_targets: list[dict[str, Any]] = []
    saturated_target_engines: list[dict[str, Any]] = []
    high_roi_underexplored: list[dict[str, Any]] = []
    recommended_max_rounds: dict[str, int] = {}

    for t in targets:
        tid = str(t["target_id"])
        ctrl = float(t["ctrl_ipsae_min"] or 0.0)
        arms = store.query_all(
            "SELECT arm_id, engine_mode, status, round_idx, stagnant_rounds, gpu_hours_spent, best_single_score, best_floor_score FROM arms WHERE target_id=?",
            (tid,),
        )
        pred_row = store.query_all(
            """
            SELECT COUNT(*) AS n, AVG(p.inference_sec) AS avg_sec
            FROM predictions p
            JOIN candidates c ON p.candidate_id = c.candidate_id
            WHERE c.target_id=? AND p.ipsae_min IS NOT NULL
            """,
            (tid,),
        )[0]
        pred_count = int(pred_row["n"] or 0)
        avg_sec = float(pred_row["avg_sec"] or 0.0)

        active = [a for a in arms if a["status"] == "ACTIVE"]
        conv = [a for a in arms if a["status"] == "CONVERGED"]
        short_conv = [a for a in conv if int(a["round_idx"] or 0) <= 2]
        grid = store.map_elites_grid(tid, limit_clusters=200)
        verified_grid = [e for e in grid if e.get("is_verified_floor")]
        n_5seed_clusters = len(verified_grid)
        arm_best_floor = max((float(a["best_floor_score"]) for a in arms if a["best_floor_score"] is not None), default=0.0)
        best_floor = float(verified_grid[0]["ipsae_worst"]) if verified_grid else arm_best_floor
        best_single = max(
            [
                max((float(a["best_single_score"]) for a in arms if a["best_single_score"] is not None), default=0.0),
                *(float(e["ipsae_best"]) for e in grid if e.get("ipsae_best") is not None),
            ]
        )
        deficit = round(best_floor - ctrl, 4)
        single_gap = round(max(0.0, best_single - best_floor), 4)

        # Recommend durable arm lifespan inversely proportional to per-prediction latency
        if avg_sec > 0 and avg_sec < 90.0:
            rec_rounds = max(default_max_rounds, 5)
        elif avg_sec >= 900.0:
            rec_rounds = max(2, min(default_max_rounds, 3))
        else:
            rec_rounds = max(3, default_max_rounds)
        recommended_max_rounds[tid] = rec_rounds

        # Detect repeated zero-gain convergence on the same (target, engine_mode)
        by_eng: dict[str, list[dict[str, Any]]] = {}
        for a in conv:
            by_eng.setdefault(str(a["engine_mode"]), []).append(a)
        for eng, eng_arms in by_eng.items():
            if len(eng_arms) >= 2:
                eng_best = max((float(a["best_floor_score"] or 0.0) for a in eng_arms), default=0.0)
                if deficit < 0.0 or eng_best < best_floor - 0.005 or len(eng_arms) >= 3:
                    saturated_target_engines.append({
                        "target_id": tid,
                        "engine_mode": eng,
                        "converged_arms": len(eng_arms),
                        "eng_best_floor": round(eng_best, 4),
                        "target_best_floor": round(best_floor, 4),
                    })

        if len(short_conv) >= 3:
            overchurned_targets.append({
                "target_id": tid,
                "short_lived_arms": len(short_conv),
                "total_arms": len(arms),
                "deficit_to_ctrl": deficit,
                "recommended_max_rounds": rec_rounds,
            })

        if len(active) == 0 and (deficit < 0.0 or single_gap >= 0.05 or pred_count < 40):
            high_roi_underexplored.append({
                "target_id": tid,
                "deficit_to_ctrl": deficit,
                "single_to_floor_gap": single_gap,
                "pred_count": pred_count,
                "avg_inference_sec": round(avg_sec, 1),
                "recommended_max_rounds": rec_rounds,
            })

        target_stats.append({
            "target_id": tid,
            "ctrl": round(ctrl, 4),
            "best_floor": round(best_floor, 4),
            "best_single": round(best_single, 4),
            "deficit_to_ctrl": deficit,
            "single_to_floor_gap": single_gap,
            "pred_count": pred_count,
            "avg_inference_sec": round(avg_sec, 1),
            "active_arms": len(active),
            "converged_arms": len(conv),
            "short_lived_arms": len(short_conv),
            "n_5seed_clusters": n_5seed_clusters,
            "recommended_max_rounds": rec_rounds,
        })

    # Recent Director turn token & tool-call efficiency audit
    recent_runs = store.query_all(
        "SELECT run_id, status, tokens_total, duration_sec, actions_json FROM director_runs ORDER BY started_at DESC LIMIT 5"
    )
    succ_runs = [r for r in recent_runs if r["status"] == "SUCCEEDED"]
    tok_vals = [int(r["tokens_total"] or 0) for r in succ_runs if int(r["tokens_total"] or 0) > 0]
    tool_counts: list[int] = []
    empty_action_turns = 0
    for r in succ_runs:
        acts = json.loads(r.get("actions_json") or "{}") if isinstance(r.get("actions_json"), str) else {}
        tcs = acts.get("tool_calls") or []
        tool_counts.append(len(tcs))
        eff = (
            len(acts.get("new_arms") or [])
            + len(acts.get("touched_wiki") or [])
            + abs(int(acts.get("concepts_delta") or 0))
            + int(acts.get("agendas_closed") or 0)
        )
        if eff == 0:
            empty_action_turns += 1

    avg_tokens = round(sum(tok_vals) / len(tok_vals)) if tok_vals else 0
    avg_tools = round(sum(tool_counts) / len(tool_counts), 1) if tool_counts else 0.0
    high_token_turns = sum(1 for v in tok_vals if v >= 450000)

    stats_24h = store.director_stats_24h()
    rolling_tpe = (
        round(int(stats_24h["tokens_24h"]) / max(1, int(stats_24h["evals_24h"])), 1)
        if int(stats_24h["tokens_24h"]) > 0
        else 0.0
    )

    alerts: list[str] = []
    horon_signals: list[str] = []

    if overchurned_targets:
        desc = ", ".join(
            f"{x['target_id']}({x['short_lived_arms']}/{x['total_arms']}条<=2轮, 建议max_rounds>={x['recommended_max_rounds']})"
            for x in overchurned_targets[:3]
        )
        alerts.append(f"[短命臂流失] {desc} 频繁 1–2 轮即收敛导致反复空置与重复唤醒；请给快靶点设 max_rounds=4–5。")
        horon_signals.append("short_arm_churn")

    if saturated_target_engines:
        desc = ", ".join(
            f"{x['target_id']}:{x['engine_mode']}(已收敛{x['converged_arms']}臂, floor={x['eng_best_floor']:.4f})"
            for x in saturated_target_engines[:3]
        )
        alerts.append(f"[同引擎零增益饱和] {desc} 存在重复低收益微调；请切换新引擎/新框架/新表位，或将算力转投高边际收益靶点。")
        horon_signals.append("engine_zero_gain")

    if high_roi_underexplored:
        high_roi_underexplored.sort(
            key=lambda x: (0 if x["deficit_to_ctrl"] < 0 else 1, -x["single_to_floor_gap"], x["pred_count"])
        )
        desc = ", ".join(
            f"{x['target_id']}(Δctrl={x['deficit_to_ctrl']:+.3f}, 未兑现单种差=+{x['single_to_floor_gap']:.3f}, 仅{x['pred_count']}评, 均{x['avg_inference_sec']:.0f}s)"
            for x in high_roi_underexplored[:4]
        )
        alerts.append(f"[高边际ROI欠探索] {desc} 当前 0 活跃臂，应优先一次性补齐持久臂。")

    if high_token_turns >= 1 or avg_tokens >= 450000 or avg_tools >= 7.0:
        alerts.append(
            f"[推理Token偏胖] 近 {len(succ_runs)} 轮均耗 {avg_tokens:,} tokens / {avg_tools} 次工具往返（24h={rolling_tpe:,.0f} tok/eval）；"
            "本简报已预聚合 7 靶点精英与臂状态，请省去串行探测，将 MCP 写入合并在 1–3 次工具轮次内完成。"
        )
        horon_signals.append("director_token_bloat")

    if empty_action_turns >= 2:
        alerts.append(f"[空转预警] 近 {len(succ_runs)} 轮出现 {empty_action_turns} 次零动作回合；若无新战略转向请 1 步快速结束。")
        horon_signals.append("exploration_redundancy")

    return {
        "alerts": alerts[:5],
        "horon_signals": sorted(set(horon_signals)),
        "overchurned_targets": overchurned_targets,
        "saturated_target_engines": saturated_target_engines,
        "high_roi_underexplored": high_roi_underexplored,
        "recommended_max_rounds": recommended_max_rounds,
        "target_stats": target_stats,
        "turn_efficiency": {
            "recent_succeeded_turns": len(succ_runs),
            "avg_tokens_per_turn": avg_tokens,
            "avg_tool_calls": avg_tools,
            "high_token_turns": high_token_turns,
            "empty_action_turns": empty_action_turns,
            "rolling_tokens_per_eval": rolling_tpe,
        },
    }


def evaluate_wake_gate(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    director_cfg: dict[str, Any] | None = None,
    force: bool = False,
    free_gpus: int | None = None,
) -> dict[str, Any]:
    """Deterministic 0-Token world-state novelty gate with RSI self-regulation (no forced cooldown by default)."""
    cfg = dict(director_cfg or load_local_settings(project_root).get("director") or {})
    enabled = bool(cfg.get("enabled", False))
    cooldown_min = max(0, int(cfg.get("cooldown_minutes", 0)))
    max_runs_day = max(0, int(cfg.get("max_runs_per_day", 48)))
    min_new_evals = max(1, int(cfg.get("min_new_evals", 16)))
    min_idle_gpus = max(1, int(cfg.get("min_idle_gpus", 2)))
    timeout_sec = max(60, int(cfg.get("turn_timeout_sec", 480)))
    max_tok_per_eval = max(1000, int(cfg.get("max_tokens_per_eval", 50000)))

    _reap_stale_running(store, timeout_sec)
    stats = store.director_stats_24h()
    watermark = store.get_flag(WATERMARK_FLAG_KEY) or {}
    last_pred_count = int(watermark.get("last_pred_count", 0))
    last_run_iso = watermark.get("last_run_at") or (stats.get("last_run") or {}).get("finished_at")
    has_prev_turn = last_run_iso is not None
    last_status = str(watermark.get("last_status") or (stats.get("last_run") or {}).get("status") or "")
    last_effective_actions = watermark.get("last_effective_actions")
    has_idle_fp = "last_idle_targets" in watermark
    last_idle_targets = set(str(x) for x in (watermark.get("last_idle_targets") or []))
    has_agenda_fp = "last_open_agenda_ids" in watermark
    last_open_agenda_ids = set(str(x) for x in (watermark.get("last_open_agenda_ids") or []))

    pred_rows = store.query_all("SELECT COUNT(*) AS n FROM predictions")
    total_preds = int(pred_rows[0]["n"] or 0) if pred_rows else 0
    new_evals = max(0, total_preds - last_pred_count)

    targets = store.query_all("SELECT target_id, ctrl_ipsae_min FROM targets ORDER BY target_id")
    active_by_target = Counter(
        str(r["target_id"]) for r in store.query_all("SELECT target_id FROM arms WHERE status='ACTIVE'")
    )
    idle_targets = [str(t["target_id"]) for t in targets if active_by_target.get(str(t["target_id"]), 0) == 0]

    new_converged = 0
    if last_run_iso:
        conv_rows = store.query_all(
            "SELECT COUNT(*) AS n FROM arms WHERE status='CONVERGED' AND updated_at > ?",
            (str(last_run_iso),),
        )
        new_converged = int(conv_rows[0]["n"] or 0) if conv_rows else 0

    open_agendas = mem.list_agendas(status="OPEN", limit=20)
    cur_agenda_ids = [str(a["agenda_id"]) for a in open_agendas]
    eff_free_gpus = int(free_gpus) if free_gpus is not None else probe_free_eligible_gpus(project_root)

    # World-state novelty checks: when cooldown_min == 0, wake immediately on genuinely new state
    # while suppressing identical-world re-wakes if the previous turn already saw the exact same state.
    new_agenda_ids = [aid for aid in cur_agenda_ids if (not has_agenda_fp or aid not in last_open_agenda_ids)]
    new_idle_targets = [tid for tid in idle_targets if (not has_idle_fp or tid not in last_idle_targets)]
    idle_starved_raw = eff_free_gpus >= min_idle_gpus and (
        len(idle_targets) >= 2 or (eff_free_gpus >= 4 and len(idle_targets) >= 1)
    )

    triggers: list[str] = []
    suppressed_repeat = False
    if open_agendas:
        if (not has_prev_turn) or bool(new_agenda_ids) or cooldown_min > 0:
            triggers.append("OPEN_AGENDA")
        else:
            suppressed_repeat = True
    if idle_starved_raw:
        if (not has_prev_turn) or bool(new_idle_targets) or new_evals >= max(1, min_new_evals // 2) or cooldown_min > 0:
            triggers.append("IDLE_GPU_STARVATION")
        else:
            suppressed_repeat = True
    if new_evals >= min_new_evals:
        triggers.append("NEW_EVAL_DELTA")
    if new_converged > 0:
        triggers.append("NEW_CONVERGED_ARM")

    now = datetime.now(timezone.utc)
    last_dt = _parse_iso(last_run_iso)
    elapsed_min = ((now - last_dt).total_seconds() / 60.0) if last_dt else None

    # Only apply gentle anti-spin backoff on FAILED/TIMEOUT or 0-action turns when cooldown_min == 0;
    # productive turns incur zero forced cooldown unless explicitly configured by the user.
    needs_error_backoff = (
        cooldown_min == 0
        and has_prev_turn
        and (last_status in {"FAILED", "TIMEOUT"} or last_effective_actions == 0)
    )
    eff_cooldown = float(cooldown_min) if cooldown_min > 0 else (RSI_BACKOFF_MINUTES if needs_error_backoff else 0.0)
    cooldown_remaining = (
        max(0.0, round(eff_cooldown - elapsed_min, 1)) if (elapsed_min is not None and eff_cooldown > 0.0) else 0.0
    )

    tokens_24h = int(stats["tokens_24h"])
    evals_24h = int(stats["evals_24h"])
    runs_24h = int(stats["runs_24h"])
    rolling_tpe = round(tokens_24h / max(1, evals_24h), 1) if tokens_24h > 0 else 0.0
    rsi_feedback = compute_director_rsi_feedback(store, mem)
    token_efficiency_warn = bool(runs_24h >= 2 and tokens_24h > 0 and rolling_tpe > max_tok_per_eval)

    should_wake = True
    block_reason: str | None = None

    if stats.get("running_run") is not None:
        should_wake = False
        block_reason = "ALREADY_RUNNING"
    elif not enabled and not force:
        should_wake = False
        block_reason = "DISABLED"
    elif not force and max_runs_day > 0 and runs_24h >= max_runs_day:
        should_wake = False
        block_reason = "DAILY_CAP_REACHED"
    elif not force and elapsed_min is not None and eff_cooldown > 0.0 and elapsed_min < eff_cooldown:
        should_wake = False
        block_reason = "RSI_ERROR_BACKOFF" if needs_error_backoff else "IN_COOLDOWN"
    elif not force and not triggers:
        should_wake = False
        block_reason = "NO_NEW_DELTA_SINCE_LAST_TURN" if suppressed_repeat else "NO_SCIENTIFIC_DELTA"

    if force and not triggers:
        triggers = ["MANUAL_FORCE"]

    return {
        "should_wake": should_wake,
        "block_reason": block_reason,
        "triggers": triggers,
        "trigger_reason": "+".join(triggers) if triggers else (block_reason or "IDLE"),
        "enabled": enabled,
        "rsi_alerts": rsi_feedback["alerts"],
        "metrics": {
            "total_predictions": total_preds,
            "new_evals_since_watermark": new_evals,
            "min_new_evals": min_new_evals,
            "open_agendas": len(open_agendas),
            "idle_targets": idle_targets,
            "new_idle_targets": new_idle_targets,
            "free_eligible_gpus": eff_free_gpus,
            "min_idle_gpus": min_idle_gpus,
            "new_converged_arms": new_converged,
            "runs_24h": runs_24h,
            "max_runs_per_day": max_runs_day,
            "tokens_24h": tokens_24h,
            "rolling_tokens_per_eval": rolling_tpe,
            "max_tokens_per_eval": max_tok_per_eval,
            "token_efficiency_warn": token_efficiency_warn,
            "cooldown_minutes": cooldown_min,
            "cooldown_remaining_min": cooldown_remaining,
            "avg_tokens_per_turn": rsi_feedback["turn_efficiency"]["avg_tokens_per_turn"],
            "avg_tool_calls": rsi_feedback["turn_efficiency"]["avg_tool_calls"],
        },
    }


def build_delta_brief(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    gate: dict[str, Any],
) -> str:
    """Build a pre-bundled, high-density scientific delta brief + RSI self-regulation feedback for Pi."""
    targets = store.query_all(
        "SELECT target_id, molecule_type, ctrl_ipsae_min, calibrated_vram_gb FROM targets ORDER BY target_id"
    )
    policy = load_strategy_policy(store)
    open_agendas = mem.list_agendas(status="OPEN", limit=10)
    rsi_fb = compute_director_rsi_feedback(store, mem)
    rec_rounds_map = rsi_fb["recommended_max_rounds"]
    tstat_map = {x["target_id"]: x for x in rsi_fb["target_stats"]}

    target_lines: list[tuple[float, str]] = []
    for t in targets:
        tid = str(t["target_id"])
        ctrl = float(t["ctrl_ipsae_min"] or 0.0)
        ts = tstat_map.get(tid) or {}
        arms = store.query_all(
            "SELECT arm_id, engine_mode, status, round_idx, best_floor_score, best_single_score FROM arms WHERE target_id=? ORDER BY updated_at DESC",
            (tid,),
        )
        active = [a for a in arms if a["status"] == "ACTIVE"]
        conv = [a for a in arms if a["status"] == "CONVERGED"]
        best_floor = float(ts.get("best_floor", 0.0))
        best_single = float(ts.get("best_single", 0.0))
        avg_sec = float(ts.get("avg_inference_sec", 0.0))
        pred_cnt = int(ts.get("pred_count", 0))
        short_cnt = int(ts.get("short_lived_arms", 0))
        n_5s_clusters = int(ts.get("n_5seed_clusters", 0))
        rec_r = int(rec_rounds_map.get(tid, policy.get("default_arm_max_rounds", 4)))

        elites = store.map_elites_grid(tid, limit_clusters=2)
        elite_str = "; ".join(
            f"{e['candidate_id']}(fl={e['ipsae_worst'] if e.get('ipsae_worst') is not None else e.get('ipsae_mean')}, "
            f"n={e['n_seeds']}, cif={'Y' if e.get('cif_relpath') else 'N'}, pae={'Y' if e.get('pae_u8_relpath') else 'N'})"
            for e in elites
        ) or "none"
        act_str = ", ".join(f"{a['arm_id']}[{a['engine_mode']} r={a['round_idx']}]" for a in active[:3]) or "IDLE"
        sig_rows = store.query_all(
            "SELECT diagnostic_sig, COUNT(*) AS n FROM candidates WHERE target_id=? AND diagnostic_sig IS NOT NULL GROUP BY diagnostic_sig ORDER BY n DESC LIMIT 3",
            (tid,),
        )
        sigs = ", ".join(f"{r['diagnostic_sig']}:{r['n']}" for r in sig_rows) or "none"
        deficit = best_floor - ctrl
        single_gap = max(0.0, best_single - best_floor)
        urgency = (deficit - 0.15 * single_gap) if len(active) == 0 else (deficit + 0.30)
        line = (
            f"- {tid} ({t['molecule_type']}, {pred_cnt}评, 均{avg_sec:.0f}s/评, 5s簇={n_5s_clusters}, 建议max_rounds={rec_r}): "
            f"ctrl={ctrl:.4f}, floor={best_floor:.4f} (Δ={deficit:+.4f}), single={best_single:.4f} (gap=+{single_gap:.4f}) | "
            f"active=[{act_str}] | conv={len(conv)}(短命={short_cnt}) | top2=[{elite_str}] | sigs=[{sigs}]"
        )
        target_lines.append((urgency, line))
    target_lines.sort(key=lambda x: x[0])

    # Pre-bundled engine scorecard summary so Pi avoids extra discovery calls
    eng_cards = compute_engine_scorecards(store)
    eng_line = " | ".join(
        f"{c['mode']}: arms={c.get('active_arms', 0)}/{c.get('total_arms', 0)} "
        f"uniq={c.get('unique_sequences', c.get('candidates', 0))} "
        f"scored={c.get('scored_sequences', 0)} "
        f"strong={c.get('strong_sequences', c.get('strong_hits', 0))} max={c.get('max_ipsae', 0.0)}"
        for c in eng_cards
        if int(c.get("total_arms") or 0) > 0 or int(c.get("candidates") or 0) > 0
    ) or "暂无引擎成绩单"

    agenda_lines = [
        f"- [{a['agenda_id']}] target={a.get('target_id') or 'GLOBAL'} type={a['agenda_type']} "
        f"prio={a['priority']}: {a['summary']}"
        + (f" (wiki: {a['wiki_ref']})" if a.get("wiki_ref") else "")
        for a in open_agendas[:6]
    ] or ["- (none)"]

    rsi_alert_lines = [f"- {al}" for al in (rsi_fb.get("alerts") or [])] or [
        "- 当前探索效率健康，无短命臂流失或 Token 冗余告警。"
    ]

    m = gate.get("metrics") or {}
    ready_envs = probe_ready_envs(project_root)
    ready_set = set(ready_envs)
    ready_line = ", ".join(ready_envs) if ready_envs else "protein.rfd4.v1, protein.mpnn.v1, protein.esmfold2.v1"
    exec_modes: list[str] = [
        "`BREADTH_DE_NOVO`",
        "`PARTIAL_DIFFUSION`",
        "`LOCAL_CDR_EVOLVE`",
        "`POINT_POLISH`",
    ]
    if "protein.bindcraft2.v1" in ready_set or "env_bindcraft2" in ready_set:
        exec_modes.append("`BINDCRAFT2_DESIGN`")
    if "protein.ppiflow.v1" in ready_set or "env_ppiflow" in ready_set:
        exec_modes.append("`PPIFLOW_GEN`")
    exec_modes_line = "、".join(exec_modes)
    free_gpus_cnt = int(m.get("free_eligible_gpus", 0))
    idle_targets_list = list(m.get("idle_targets") or [])
    idle_cnt = len(idle_targets_list)
    shard_min = float(policy.get("target_shard_minutes", 25.0))

    brief = "\n".join(
        [
            "你是 Protein Studio 的自主科研主脑（Research Director）。长期目标：在锁定官方评测协议（ESMFold2 fp32 + full_msa + asym ipSAE_min）下最大化 7 靶点 Worst-Floor 得分与结构多样性，并通过 RSI 持续优化自身推理与探索效率。",
            f"触发原因: {gate.get('trigger_reason')} | 空闲可用 GPU: {free_gpus_cnt} | 空置靶点({idle_cnt}): {', '.join(idle_targets_list) or '无'} | 新增评价: {m.get('new_evals_since_watermark', 0)} | gen:eval={policy['gen_eval_slot_ratio']:.2f} | 分片目标={shard_min:.0f}m/片",
            f"集群 READY 环境: {ready_line}（端到端可执行：{exec_modes_line}；已启用自适应多卡分片、5-seed 精英父本轮转、EGFR/超长靶点表位自动裁剪与结构引导 PointPolish）",
            f"引擎实证成绩单: {eng_line}",
            "",
            "## 七靶点预聚合态势（已内联 Top-2 簇精英与 CIF/PAE 可用性，按紧迫度排序）",
            *[ln for _, ln in target_lines],
            "",
            "## RSI 探索效率与防冗余自省反馈（请据此主动规避低效耗 Token 与无效重复探索）",
            *rsi_alert_lines,
            "",
            "## 待处理 Horon 研究议程 (OPEN)",
            *agenda_lines,
            "",
            "## 本轮高效收敛契约（以 RSI 自省替代僵化限流）",
            "1. **省去重复只读探测**：上方已内联 7 靶点实测分数、Top-2 精英 `candidate_id`、CIF/PAE 状态与引擎成绩单。仅在确实需要查阅某篇 Wiki 历史细节或 Horon 记忆时再调用 `wiki_query`/`memory_recall`，尽量将本轮工具往返控制在 **1–3 次**（优先单次批量执行 MCP 动作），显著压低无谓上下文 Token。",
            "2. **一次性补齐高边际 ROI 空置靶点 & 多引擎破局**：当存在空闲 GPU 与空置靶点时，优先覆盖所有有真实提升空间的空置靶点（特别是低于 `ctrl`、单种子-floor 差额大或 `5s簇` 稀缺的靶点），并按上表 `建议max_rounds`（通常 `3–5` 轮）配置持久臂；对已连续零增益饱和的 `(target, engine)` 严禁重复微调，应积极启用异构引擎（如已 READY 的 `BINDCRAFT2_DESIGN`、`PPIFLOW_GEN`）或切换表位/框架破局。",
            "3. **原生 Post-Commit + Rollback**：有新实证结论才增量写入 Obsidian Vault（`wiki_write`，最多 1–2 篇，带数值证据与 `[[wikilinks]]`）及精炼 Horon 概念（`memory_upsert`，含 `evidence.display_title` 与 `kb_path`）；可通过 `evolution_review` 结单议程或温和微调 `strategy_policy`（含 `target_shard_minutes`/`default_arm_max_rounds`）。",
            "4. **允许零冗余退出**：若经核对所有高 ROI 靶点均在高效推进、无需新臂或战略转向，请直接 1 步结束并输出 `actions: []`，切勿为了填满格式制造垃圾臂或水文。",
            "5. **绝对红线**：严禁修改锁定裁判文件（`esmfold2_runner.py`、`metrics.py`、`submit_gate.py`）。",
            "6. 完成后在末尾输出一行紧凑 JSON 总结：",
            '```json\n{"conclusion": "<一句简明中文科研结论>", "actions": ["<动作1>", "<动作2>"]}\n```',
        ]
    )
    return brief


def _extract_conclusion_json(text: str) -> tuple[str, list[str]]:
    if not text:
        return "", []
    # 1) Prefer fenced ```json ... ``` block near the end
    blocks = re.findall(r"```json\s*(\{[\s\S]*?\})\s*```", text)
    for raw in reversed(blocks):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("conclusion"):
                acts = obj.get("actions")
                return str(obj["conclusion"]).strip(), [str(a) for a in acts] if isinstance(acts, list) else []
        except json.JSONDecodeError:
            continue
    # 2) Also unwrap bare JSON object lines (when model omits markdown code fences)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines[-5:]):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict) and obj.get("conclusion"):
                    acts = obj.get("actions")
                    return str(obj["conclusion"]).strip(), [str(a) for a in acts] if isinstance(acts, list) else []
            except json.JSONDecodeError:
                continue
    return (lines[-1][:240] if lines else ""), []


def parse_pi_json_output(raw_stdout: str) -> dict[str, Any]:
    """Parse Pi `--mode json` NDJSON stream (with graceful plain-text fallback)."""
    tokens_in = 0
    tokens_out = 0
    tokens_total = 0
    tool_calls: list[str] = []
    assistant_chunks: list[str] = []
    parsed_any_json = False

    for line in (raw_stdout or "").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        parsed_any_json = True

        # Extract usage from message_end / turn_end / top-level usage objects
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
        usage = None
        if msg and isinstance(msg.get("usage"), dict):
            usage = msg["usage"]
        elif isinstance(ev.get("usage"), dict):
            usage = ev["usage"]

        ev_type = str(ev.get("type") or "")
        if usage and ev_type in {"message_end", "turn_end", "result", ""}:
            inp = int(usage.get("input") or usage.get("input_tokens") or 0)
            inp += int(usage.get("cacheRead") or usage.get("cache_read_input_tokens") or 0)
            inp += int(usage.get("cacheWrite") or usage.get("cache_creation_input_tokens") or 0)
            out = int(usage.get("output") or usage.get("output_tokens") or 0)
            tot = int(usage.get("totalTokens") or usage.get("total_tokens") or (inp + out))
            tokens_in += inp
            tokens_out += out
            tokens_total += tot

        if msg and msg.get("role") == "assistant" and ev_type in {"message_end", ""}:
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = str(block.get("type") or "")
                    if btype == "text" and block.get("text"):
                        assistant_chunks.append(str(block["text"]))
                    elif btype in {"toolCall", "tool_use"} and block.get("name"):
                        tool_calls.append(str(block["name"]))
            elif isinstance(content, str) and content.strip():
                assistant_chunks.append(content)

    final_text = "\n".join(assistant_chunks).strip() if parsed_any_json else (raw_stdout or "").strip()
    conclusion, structured_actions = _extract_conclusion_json(final_text)
    if tokens_total == 0 and (tokens_in + tokens_out) > 0:
        tokens_total = tokens_in + tokens_out

    return {
        "tokens_input": tokens_in,
        "tokens_output": tokens_out,
        "tokens_total": tokens_total,
        "tool_calls": tool_calls,
        "final_text": final_text,
        "conclusion": conclusion,
        "structured_actions": structured_actions,
    }


def _default_pi_executor(
    project_root: Path,
    prompt: str,
    *,
    pi_bin: str,
    model: str = "",
    timeout_sec: int = 480,
) -> dict[str, Any]:
    resolved = _resolve_pi_binary(pi_bin)
    if not resolved:
        return {
            "exit_code": 127,
            "stdout": "",
            "stderr": f"Pi executable not found: {pi_bin}",
            "timed_out": False,
        }
    cmd = [resolved, "-p", "--mode", "json", "--no-session", "--approve"]
    if model:
        cmd.extend(["--model", model])
    cmd.extend(["--", prompt])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            start_new_session=True,
        )
        return {
            "exit_code": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "exit_code": -1,
            "stdout": (exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            "stderr": f"Pi turn exceeded timeout ({timeout_sec}s)",
            "timed_out": True,
        }


def run_director_once(
    project_root: Path,
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    force: bool = False,
    dry_run: bool = False,
    free_gpus: int | None = None,
    executor: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate 0-Token watermark gate and execute at most one single-flight bounded Pi turn."""
    root = Path(project_root).resolve()
    local_cfg = load_local_settings(root)
    dcfg = dict(local_cfg.get("director") or {})
    gate = evaluate_wake_gate(root, store, mem, director_cfg=dcfg, force=force, free_gpus=free_gpus)

    if dry_run or not gate["should_wake"]:
        return {
            "woke": False,
            "gate": gate,
            "brief_preview": build_delta_brief(root, store, mem, gate) if dry_run else None,
            "run": None,
        }

    lock_path = root / "runs/_flywheel/director.lock"
    with _director_lock(lock_path) as acquired:
        if not acquired:
            gate["should_wake"] = False
            gate["block_reason"] = "ALREADY_RUNNING"
            return {"woke": False, "gate": gate, "run": None}

        run_id = f"dir-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        brief = build_delta_brief(root, store, mem, gate)
        log_dir = root / "runs/_flywheel/logs/director"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{run_id}.jsonl"
        log_rel = str(log_file.relative_to(root))

        # Deterministic pre-turn snapshot for exact post-turn delta auditing
        pre_arms = {str(r["arm_id"]) for r in store.query_all("SELECT arm_id FROM arms")}
        pre_concepts = len(mem.list_concepts(limit=500))
        pre_open_agendas = len(mem.list_agendas(status="OPEN", limit=100))
        vdir = ensure_vault_initialized(root)
        pre_vault_notes = {n["path"]: n["line_count"] for n in list_vault_notes(vdir)}

        store.start_director_run(
            run_id,
            trigger_reason=str(gate["trigger_reason"]),
            trigger_info=gate["metrics"],
            brief_summary=brief[:1200],
            log_relpath=log_rel,
        )

        t0 = time.monotonic()
        exec_fn = executor or _default_pi_executor
        raw = exec_fn(
            root,
            brief,
            pi_bin=str(dcfg.get("pi_bin") or "pi"),
            model=str(dcfg.get("model") or ""),
            timeout_sec=int(dcfg.get("turn_timeout_sec", 480)),
        )
        duration_sec = time.monotonic() - t0

        stdout = str(raw.get("stdout") or "")
        stderr = str(raw.get("stderr") or "")
        exit_code = int(raw.get("exit_code", 0))
        timed_out = bool(raw.get("timed_out", False))

        log_payload = stdout
        if stderr.strip():
            log_payload = f"{stdout}\n--- STDERR ---\n{stderr}\n"
        log_file.write_text(log_payload, encoding="utf-8")

        parsed = parse_pi_json_output(stdout)

        # Deterministic post-turn DB/Vault deltas
        post_arms = {str(r["arm_id"]) for r in store.query_all("SELECT arm_id FROM arms")}
        new_arms = sorted(post_arms - pre_arms)
        post_concepts = len(mem.list_concepts(limit=500))
        post_open_agendas = len(mem.list_agendas(status="OPEN", limit=100))
        post_vault_notes = {n["path"]: n["line_count"] for n in list_vault_notes(vdir)}
        touched_notes = sorted(
            p for p, lines in post_vault_notes.items() if pre_vault_notes.get(p) != lines
        )

        status = "TIMEOUT" if timed_out else ("SUCCEEDED" if exit_code == 0 else "FAILED")
        conclusion = parsed["conclusion"]
        if not conclusion:
            if timed_out:
                conclusion = f"Director 回合超时 ({int(dcfg.get('turn_timeout_sec', 480))}s)"
            elif exit_code != 0:
                conclusion = (stderr.strip() or f"Pi 退出码 {exit_code}")[:240]
            else:
                conclusion = f"完成本轮巡检：新增 {len(new_arms)} 臂，更新 {len(touched_notes)} 篇知识库"

        actions = {
            "new_arms": new_arms,
            "touched_wiki": touched_notes,
            "concepts_delta": post_concepts - pre_concepts,
            "agendas_closed": max(0, pre_open_agendas - post_open_agendas),
            "tool_calls": parsed["tool_calls"][:40],
            "reported_actions": parsed["structured_actions"][:10],
        }

        run_row = store.finish_director_run(
            run_id,
            status=status,
            conclusion=conclusion,
            actions=actions,
            tokens_input=parsed["tokens_input"],
            tokens_output=parsed["tokens_output"],
            tokens_total=parsed["tokens_total"],
            duration_sec=duration_sec,
            exit_code=exit_code,
        )

        # Advance world-state watermark so identical post-turn state never spins without real new delta
        pred_rows = store.query_all("SELECT COUNT(*) AS n FROM predictions")
        cur_preds = int(pred_rows[0]["n"] or 0) if pred_rows else 0
        post_active_by_target = Counter(
            str(r["target_id"]) for r in store.query_all("SELECT target_id FROM arms WHERE status='ACTIVE'")
        )
        post_idle_targets = [
            str(t["target_id"])
            for t in store.query_all("SELECT target_id FROM targets ORDER BY target_id")
            if post_active_by_target.get(str(t["target_id"]), 0) == 0
        ]
        post_agenda_ids = [str(a["agenda_id"]) for a in mem.list_agendas(status="OPEN", limit=20)]
        effective_actions = (
            len(new_arms)
            + len(touched_notes)
            + abs(post_concepts - pre_concepts)
            + max(0, pre_open_agendas - post_open_agendas)
        )
        store.set_flag(
            WATERMARK_FLAG_KEY,
            {
                "last_pred_count": cur_preds,
                "last_run_at": utc_now(),
                "last_run_id": run_id,
                "last_status": status,
                "last_idle_targets": post_idle_targets,
                "last_open_agenda_ids": post_agenda_ids,
                "last_effective_actions": effective_actions,
            },
        )

        return {"woke": True, "gate": gate, "run": run_row}


def run_director_daemon(
    project_root: Path,
    *,
    check_interval_sec: float = 120.0,
    max_cycles: int = 0,
) -> None:
    """Zero-token event watcher daemon that hot-reloads settings.yaml and wakes Pi only on real deltas."""
    root = Path(project_root).resolve()
    fly_root = root / "runs/_flywheel"
    store = FlywheelStore(fly_root / "flywheel.sqlite")
    mem = MemoryStore(fly_root / "memory.sqlite")

    stop_flag = False

    def _stop(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    cycle = 0
    while not stop_flag:
        cycle += 1
        try:
            res = run_director_once(root, store, mem)
            summary = {
                "cycle": cycle,
                "ts": utc_now(),
                "woke": res["woke"],
                "reason": res["gate"].get("trigger_reason"),
                "block": res["gate"].get("block_reason"),
                "run_id": (res.get("run") or {}).get("run_id"),
                "status": (res.get("run") or {}).get("status"),
                "tokens": (res.get("run") or {}).get("tokens_total"),
            }
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"cycle": cycle, "ts": utc_now(), "error": str(exc)}, ensure_ascii=False), flush=True)

        if max_cycles > 0 and cycle >= max_cycles:
            break
        sleep_left = max(5.0, float(check_interval_sec))
        while sleep_left > 0.0 and not stop_flag:
            time.sleep(min(1.0, sleep_left))
            sleep_left -= 1.0

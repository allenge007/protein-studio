"""Tests for the event-driven, budget-bounded Research Director autopilot."""
from __future__ import annotations

import json
from pathlib import Path

from src.core.config import load_local_settings, save_local_settings
from src.core.store import FlywheelStore
from src.director import (
    build_delta_brief,
    evaluate_wake_gate,
    parse_pi_json_output,
    run_director_once,
)
from src.memory import MemoryStore, bootstrap_protein_memory


def _seed_env(tmp_path: Path) -> tuple[FlywheelStore, MemoryStore]:
    root = tmp_path / "runs/_flywheel"
    store = FlywheelStore(root / "flywheel.sqlite")
    mem = MemoryStore(root / "memory.sqlite")
    bootstrap_protein_memory(mem)
    for tid, ctrl in (("TNFA", 0.5368), ("EGFR", 0.3588), ("TFR1", 0.1489)):
        store.upsert_target(
            tid,
            molecule_type="VHH",
            len_min=100,
            len_max=150,
            construct_sha256="sha",
            shared_dir=str(tmp_path / "runs/_shared_targets" / tid),
            ctrl_ipsae_min=ctrl,
        )
        store.create_arm(f"{tid}-partial-v8", target_id=tid, epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    return store, mem


def test_director_wake_gate_budget_cooldown_and_triggers(tmp_path: Path):
    store, mem = _seed_env(tmp_path)

    # 1) Disabled by default -> 0 tokens
    g0 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=4)
    assert g0["should_wake"] is False and g0["block_reason"] == "DISABLED"

    # Enable director with bounded budget
    save_local_settings(
        tmp_path,
        {
            "director_enabled": True,
            "director_cooldown_minutes": 45,
            "director_max_runs_per_day": 4,
            "director_min_new_evals": 10,
        },
    )
    assert load_local_settings(tmp_path)["director"]["enabled"] is True

    # 2) All targets active, no agendas, no new evals -> NO_SCIENTIFIC_DELTA (0 tokens!)
    g1 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=4)
    assert g1["should_wake"] is False and g1["block_reason"] == "NO_SCIENTIFIC_DELTA"

    # 3) Open Horon agenda -> wakes cleanly with OPEN_AGENDA
    mem.create_agenda(
        source_concept="trigger_alt_engine_research",
        agenda_type="ENGINE_TRIAL",
        target_id="TNFA",
        priority=2.0,
        summary="TNFA stalled below control",
    )
    g2 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=0)
    assert g2["should_wake"] is True and "OPEN_AGENDA" in g2["triggers"]

    # 4) Close agenda, converge 2 targets while 2 GPUs free -> IDLE_GPU_STARVATION wakes cleanly
    for ag in mem.list_agendas(status="OPEN"):
        mem.update_agenda(ag["agenda_id"], status="DONE")
    store.update_arm("TNFA-partial-v8", status="CONVERGED")
    store.update_arm("EGFR-partial-v8", status="CONVERGED")
    g3 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=2)
    assert g3["should_wake"] is True and "IDLE_GPU_STARVATION" in g3["triggers"]

    # 4b) Steady cooldown: IDLE_GPU_STARVATION must NOT halve cooldown_minutes (prevents daily-cap burnout)
    from datetime import datetime, timedelta, timezone

    twenty_five_min_ago = (datetime.now(timezone.utc) - timedelta(minutes=25)).isoformat()
    store.set_flag("director_watermark", {"last_pred_count": 0, "last_run_at": twenty_five_min_ago})
    g3_cool = evaluate_wake_gate(tmp_path, store, mem, free_gpus=6)
    assert g3_cool["should_wake"] is False and g3_cool["block_reason"] == "IN_COOLDOWN"
    assert g3_cool["metrics"]["cooldown_remaining_min"] >= 19.0
    store.set_flag("director_watermark", {"last_pred_count": 0, "last_run_at": None})

    # 5) Daily cap blocks wake-ups once max_runs_per_day reached
    for i in range(4):
        rid = f"dir-cap-{i}"
        store.start_director_run(rid, trigger_reason="TEST")
        store.finish_director_run(rid, status="SUCCEEDED", tokens_total=500)
    g4 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=4)
    assert g4["should_wake"] is False and g4["block_reason"] == "DAILY_CAP_REACHED"


def test_parse_pi_json_and_director_once_audit_trail(tmp_path: Path):
    store, mem = _seed_env(tmp_path)
    save_local_settings(tmp_path, {"director_enabled": True, "director_cooldown_minutes": 45})
    mem.create_agenda(
        source_concept="trigger_alt_engine_research",
        agenda_type="ENGINE_TRIAL",
        target_id="TNFA",
        priority=2.0,
        summary="Open alternative engine arm for TNFA",
    )

    ndjson = "\n".join(
        [
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "toolCall", "name": "open_or_update_arm"}],
                        "usage": {"input": 1200, "cacheRead": 300, "output": 180, "totalTokens": 1680},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "text",
                                "text": '已完成复盘。\n```json\n{"conclusion": "为 TNFA 开启 BindCraft2 替代引擎臂并更新靶点档案", "actions": ["open_arm:TNFA-bc2-v1"]}\n```',
                            }
                        ],
                        "usage": {"input": 800, "output": 120, "totalTokens": 920},
                    },
                }
            ),
        ]
    )
    parsed = parse_pi_json_output(ndjson)
    assert parsed["tokens_total"] == 2600
    assert parsed["tokens_input"] == 2300
    assert parsed["tokens_output"] == 300
    assert parsed["tool_calls"] == ["open_or_update_arm"]
    assert "BindCraft2" in parsed["conclusion"]

    # Dry run never invokes executor
    called = {"n": 0}

    def _fake_exec(project_root: Path, prompt: str, **_kw):
        called["n"] += 1
        store.create_arm("TNFA-bc2-v1", target_id="TNFA", epitope_id="E2", engine_mode="BINDCRAFT2_DESIGN", recipe={})
        for ag in mem.list_agendas(status="OPEN"):
            mem.update_agenda(ag["agenda_id"], status="DONE")
        return {"exit_code": 0, "stdout": ndjson, "stderr": "", "timed_out": False}

    dry = run_director_once(tmp_path, store, mem, dry_run=True, free_gpus=3, executor=_fake_exec)
    assert dry["woke"] is False and called["n"] == 0 and "TNFA" in (dry["brief_preview"] or "")

    # Real run executes once, captures exact DB deltas & token usage, and enforces cooldown afterward
    res = run_director_once(tmp_path, store, mem, free_gpus=3, executor=_fake_exec)
    assert res["woke"] is True and called["n"] == 1
    run_row = res["run"]
    assert run_row["status"] == "SUCCEEDED"
    assert run_row["tokens_total"] == 2600
    assert run_row["actions"]["new_arms"] == ["TNFA-bc2-v1"]
    assert run_row["actions"]["agendas_closed"] == 1
    assert (tmp_path / run_row["log_relpath"]).is_file()

    # Immediate re-check is blocked by IN_COOLDOWN (0 tokens spent!)
    second = run_director_once(tmp_path, store, mem, free_gpus=3, executor=_fake_exec)
    assert second["woke"] is False and second["gate"]["block_reason"] == "IN_COOLDOWN"
    assert called["n"] == 1


def test_rsi_zero_cooldown_novelty_gate_and_efficiency_feedback(tmp_path: Path):
    from src.director import compute_director_rsi_feedback
    from src.rsi import run_online_rsi_cycle

    store, mem = _seed_env(tmp_path)
    store.upsert_target(
        "IL7RA", molecule_type="minibinder", len_min=40, len_max=100,
        construct_sha256="sha-il7", shared_dir=str(tmp_path / "runs/_shared_targets/IL7RA"), ctrl_ipsae_min=0.50,
    )
    store.upsert_target(
        "TNFR1", molecule_type="VHH", len_min=100, len_max=150,
        construct_sha256="sha-tnfr1", shared_dir=str(tmp_path / "runs/_shared_targets/TNFR1"), ctrl_ipsae_min=0.67,
    )

    # Seed short-lived churn on TNFR1 (3 converged arms with round_idx<=2) + high single_to_floor_gap on IL7RA
    for i in range(3):
        aid = f"TNFR1-short-{i}"
        store.create_arm(aid, target_id="TNFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={"max_rounds": 2})
        store.update_arm(aid, status="CONVERGED", round_idx=2, best_floor_score=0.70, best_single_score=0.71)
    store.create_arm("IL7RA-init", target_id="IL7RA", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={"max_rounds": 2})
    store.update_arm("IL7RA-init", status="CONVERGED", round_idx=2, best_floor_score=0.79, best_single_score=0.88)
    store.record_candidate("IL7RA-c1", target_id="IL7RA", arm_id="IL7RA-init", parent_backbone_id="bb", sequence="A" * 60, t0_pass=True)
    store.record_prediction("IL7RA-p1", candidate_id="IL7RA-c1", protocol_digest="proto", seed=42, tier="T2", ipsae_min=0.88, inference_sec=45.0)

    # Record a bloated recent Director turn (850k tokens, 10 tool calls)
    store.start_director_run("dir-bloat", trigger_reason="TEST")
    store.finish_director_run(
        "dir-bloat",
        status="SUCCEEDED",
        tokens_total=850000,
        actions={"new_arms": ["TNFR1-short-0"], "tool_calls": ["codemode"] * 10},
    )

    # Configure pure RSI event-driven mode: cooldown=0, unlimited daily runs (0)
    save_local_settings(
        tmp_path,
        {
            "director_enabled": True,
            "director_cooldown_minutes": 0,
            "director_max_runs_per_day": 0,
            "director_min_new_evals": 10,
        },
    )

    # 1) RSI feedback detects short-lived churn, high-ROI underexplored IL7RA, and token bloat
    fb = compute_director_rsi_feedback(store, mem)
    assert any(x["target_id"] == "TNFR1" for x in fb["overchurned_targets"])
    assert any(x["target_id"] == "IL7RA" for x in fb["high_roi_underexplored"])
    assert "short_arm_churn" in fb["horon_signals"]
    assert "director_token_bloat" in fb["horon_signals"]

    # 2) Online RSI cycle lights Horon efficiency sensors cleanly
    cycle = run_online_rsi_cycle(store, root_dir=tmp_path / "runs/_flywheel", memory_store=mem)
    assert "director_rsi" in cycle and len(cycle["director_rsi"]["alerts"]) >= 2

    # 3) Zero-cooldown novelty gate wakes immediately on new idle targets (IL7RA + TNFR1)
    g0 = evaluate_wake_gate(tmp_path, store, mem, free_gpus=6)
    assert g0["should_wake"] is True and g0["metrics"]["cooldown_minutes"] == 0
    brief = build_delta_brief(tmp_path, store, mem, g0)
    assert "RSI 探索效率与防冗余自省反馈" in brief and "TNFR1" in brief and "IL7RA" in brief

    # 4) Execute turn that opens an arm for IL7RA (leaving TNFR1 idle intentionally):
    # immediate re-check with IDENTICAL world state must NOT spin!
    def _exec_il7ra(project_root: Path, prompt: str, **_kw):
        store.create_arm("IL7RA-v2", target_id="IL7RA", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={"max_rounds": 4})
        return {"exit_code": 0, "stdout": '{"conclusion": "补开 IL7RA 持久臂", "actions": ["open:IL7RA-v2"]}', "stderr": "", "timed_out": False}

    r1 = run_director_once(tmp_path, store, mem, free_gpus=6, executor=_exec_il7ra)
    assert r1["woke"] is True
    r2 = run_director_once(tmp_path, store, mem, free_gpus=6, executor=_exec_il7ra)
    assert r2["woke"] is False and r2["gate"]["block_reason"] == "NO_NEW_DELTA_SINCE_LAST_TURN"

    # 5) The moment a NEW target goes idle (EGFR converges), cooldown=0 wakes IMMEDIATELY with zero delay!
    store.update_arm("EGFR-partial-v8", status="CONVERGED")
    g_new = evaluate_wake_gate(tmp_path, store, mem, free_gpus=6)
    assert g_new["should_wake"] is True and "EGFR" in g_new["metrics"]["new_idle_targets"]

    # 6) On a FAILED turn under cooldown=0, RSI error backoff protects against rapid failure loops
    def _exec_fail(project_root: Path, prompt: str, **_kw):
        return {"exit_code": 1, "stdout": "", "stderr": "gateway error", "timed_out": False}

    r_fail = run_director_once(tmp_path, store, mem, free_gpus=6, executor=_exec_fail)
    assert r_fail["woke"] is True and r_fail["run"]["status"] == "FAILED"
    g_backoff = evaluate_wake_gate(tmp_path, store, mem, free_gpus=6)
    assert g_backoff["should_wake"] is False and g_backoff["block_reason"] == "RSI_ERROR_BACKOFF"

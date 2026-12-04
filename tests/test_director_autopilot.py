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

"""Tests for Horon Review Commit (post_commit/pre_approval/rollback), legacy migration, and RSI policy triggers."""
from __future__ import annotations

from pathlib import Path
import sqlite3

from src.memory import (
    MemoryStore,
    bootstrap_protein_memory,
    evaluate_policy_triggers,
    evaluate_tool_guard,
    is_concept_lit,
    process_sensor_event,
    reset_sensors,
)


def test_legacy_memory_schema_migrates_without_data_loss(tmp_path: Path):
    db_path = tmp_path / "memory.sqlite"
    con = sqlite3.connect(str(db_path))
    con.executescript(
        """
        CREATE TABLE concepts (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            name            TEXT UNIQUE NOT NULL,
            kind            TEXT NOT NULL DEFAULT 'recipe',
            role            TEXT NOT NULL DEFAULT 'plain' CHECK(role IN ('plain','sensor','logic','guard')),
            target_id       TEXT,
            when_to_read    TEXT NOT NULL DEFAULT '',
            content         TEXT NOT NULL DEFAULT '',
            activation_type TEXT CHECK(activation_type IN ('CHAIN','AND','OR')),
            lifespan        TEXT NOT NULL DEFAULT 'session' CHECK(lifespan IN ('turn','session','permanent')),
            is_active       INTEGER NOT NULL DEFAULT 0,
            status          TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','retired')),
            hit_count       INTEGER NOT NULL DEFAULT 0,
            help_count      INTEGER NOT NULL DEFAULT 0,
            fail_count      INTEGER NOT NULL DEFAULT 0,
            block_count     INTEGER NOT NULL DEFAULT 0,
            tags_json       TEXT NOT NULL DEFAULT '[]',
            evidence_json   TEXT NOT NULL DEFAULT '{}',
            created_at      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );
        CREATE TABLE sensor_hooks (
            sensor_concept_id INTEGER PRIMARY KEY,
            event_type        TEXT NOT NULL CHECK(event_type IN ('tool_call','tool_result','user_message','model_message')),
            tool              TEXT,
            match_pattern     TEXT NOT NULL,
            jev_question      TEXT,
            jev_threshold     REAL DEFAULT 0.65
        );
        INSERT INTO concepts(name, kind, role, content, created_at, updated_at)
        VALUES ('legacy_note', 'principle', 'plain', 'preserved across migration', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        """
    )
    con.commit()
    con.close()

    mem = MemoryStore(db_path)
    preserved = mem.get_concept("legacy_note")
    assert preserved is not None and preserved["content"] == "preserved across migration"

    # Now role='trigger' and event_type='rsi_tick' must be accepted after migration
    bootstrap_protein_memory(mem)
    assert len(mem.list_concepts()) >= 19  # 18 seeded + 1 preserved legacy_note
    assert mem.get_concept("trigger_rebalance_eval_priority") is not None


def test_tiered_review_commit_and_rollback(tmp_path: Path):
    mem = MemoryStore(tmp_path / "memory.sqlite")

    # 1) Plain concept defaults to post_commit (immediately active, reversible via rollback)
    r1 = mem.stage_or_apply_concept(
        "recipe_test_plain",
        kind="recipe",
        role="plain",
        when_to_read="testing plain post_commit",
        content="Initial v1 note",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
        rationale="Create initial note",
    )
    assert r1["applied"] is True
    assert r1["review"]["review_mode"] == "post_commit"
    assert r1["concept"]["pending_approval"] == 0
    assert r1["concept"]["kb_path"] == "04_models_and_recipes/Multi_Engine_Selection.md"

    # Update plain concept -> rollback restores v1 content
    r2 = mem.stage_or_apply_concept(
        "recipe_test_plain",
        kind="recipe",
        role="plain",
        when_to_read="testing plain post_commit",
        content="Updated v2 note",
        rationale="Update to v2",
    )
    assert mem.get_concept("recipe_test_plain")["content"] == "Updated v2 note"
    # Note: coalesce_pending merges unapproved edits onto the earliest snapshot; rollback deletes back to pre-create state!
    # Approve r1 first when testing separate update rollback:
    rb_all = mem.rollback_review(r2["review"]["id"])
    assert rb_all["ok"] is True and rb_all["status"] == "rolled_back"
    assert mem.get_concept("recipe_test_plain") is None

    # Test create -> approve -> update -> rollback restores v1
    c1 = mem.stage_or_apply_concept("recipe_v1", kind="recipe", role="plain", content="V1 text")
    mem.approve_review(c1["review"]["id"])
    c2 = mem.stage_or_apply_concept("recipe_v1", kind="recipe", role="plain", content="V2 text")
    assert mem.get_concept("recipe_v1")["content"] == "V2 text"
    mem.rollback_review(c2["review"]["id"])
    assert mem.get_concept("recipe_v1")["content"] == "V1 text"

    # Test 0-diff suppression: direct no-op and A -> B -> A coalesced revert auto-cancel pending review
    noop = mem.record_review_snapshot(
        entity_type="policy",
        entity_key="strategy_policy",
        action_kind="update",
        review_mode="post_commit",
        title="Noop policy",
        before={"gen_eval_slot_ratio": 0.7},
        after={"gen_eval_slot_ratio": 0.7},
    )
    assert noop is None
    step_ab = mem.record_review_snapshot(
        entity_type="policy",
        entity_key="strategy_policy",
        action_kind="update",
        review_mode="post_commit",
        title="A->B",
        before={"gen_eval_slot_ratio": 0.7},
        after={"gen_eval_slot_ratio": 0.6},
    )
    assert step_ab is not None and step_ab["status"] == "pending"
    step_ba = mem.record_review_snapshot(
        entity_type="policy",
        entity_key="strategy_policy",
        action_kind="update",
        review_mode="post_commit",
        title="B->A",
        before={"gen_eval_slot_ratio": 0.6},
        after={"gen_eval_slot_ratio": 0.7},
    )
    assert step_ba is None
    assert mem.list_reviews(status="pending") == []

    # 2) Authentic Horon Post-Commit: guard concepts apply immediately without blocking, and 1-click rollback removes the guard
    g_live = mem.stage_or_apply_concept(
        "guard_post_commit_demo",
        kind="guardrail",
        role="guard",
        when_to_read="testing authentic post_commit guard",
        content="Block demo tool immediately",
        tool_guard={"tool": "submit_batch", "args_pattern": "POST_TARGET", "action": "block"},
        rationale="Add immediate reversible guard",
    )
    assert g_live["applied"] is True
    assert g_live["review"]["review_mode"] == "post_commit"
    assert g_live["concept"]["pending_approval"] == 0
    assert evaluate_tool_guard(mem, "submit_batch", {"target_id": "POST_TARGET"})["decision"] == "block"
    mem.rollback_review(g_live["review"]["id"])
    assert mem.get_concept("guard_post_commit_demo") is None
    assert evaluate_tool_guard(mem, "submit_batch", {"target_id": "POST_TARGET"})["decision"] == "allow"

    # 3) Explicit opt-in require_approval=True still supports pre_approval staging
    g = mem.stage_or_apply_concept(
        "guard_pending_demo",
        kind="guardrail",
        role="guard",
        when_to_read="testing explicit pre_approval guard",
        content="Block demo tool",
        tool_guard={"tool": "submit_batch", "args_pattern": "DEMO_TARGET", "action": "block"},
        require_approval=True,
        rationale="Add explicitly gated guard",
    )
    assert g["applied"] is False
    assert g["review"]["review_mode"] == "pre_approval"
    assert g["concept"]["pending_approval"] == 1
    assert g["review"]["status"] == "pending"

    # Before approval, tool guard must NOT block
    pre_check = evaluate_tool_guard(mem, "submit_batch", {"target_id": "DEMO_TARGET"})
    assert pre_check["decision"] == "allow"

    # Approve review -> guard becomes active and blocks!
    app = mem.approve_review(g["review"]["id"])
    assert len(app["approved"]) == 1
    assert mem.get_concept("guard_pending_demo")["pending_approval"] == 0
    post_check = evaluate_tool_guard(mem, "submit_batch", {"target_id": "DEMO_TARGET"})
    assert post_check["decision"] == "block"
    assert post_check["guards"][0]["name"] == "guard_pending_demo"


def test_horon_policy_trigger_circuits_inhibition_cooldown_and_agendas(tmp_path: Path):
    mem = MemoryStore(tmp_path / "memory.sqlite")
    bootstrap_protein_memory(mem)

    # 1) Eval backlog reflex fires bounded policy_adjust_fn
    lit = process_sensor_event(
        mem,
        "rsi_tick",
        "EVAL_BACKLOG_HIGH queued_eval=14 queued_gen=1",
        use_jev=False,
    )
    assert any(x["name"] == "sensor_eval_backlog" for x in lit)

    calls: list[tuple[str, dict]] = []

    def _adjust(action_type: str, payload: dict, ctx: dict) -> dict:
        calls.append((action_type, payload))
        return {"applied": True, "delta": payload.get("delta_gen_eval_ratio")}

    fired = evaluate_policy_triggers(mem, {"queued_eval": 14}, policy_adjust_fn=_adjust)
    assert any(f["name"] == "trigger_rebalance_eval_priority" and f["applied"] is True for f in fired)
    assert calls and calls[0][0] == "ADJUST_GEN_EVAL_RATIO"

    # Cooldown suppresses immediate re-fire unless ignore_cooldown=True
    fired_again = evaluate_policy_triggers(mem, {"queued_eval": 14}, policy_adjust_fn=_adjust)
    assert not any(f["name"] == "trigger_rebalance_eval_priority" for f in fired_again)

    reset_sensors(mem, lifespan="turn")

    # 2) Target ceiling hit + inhibitor veto test
    process_sensor_event(mem, "arm_stagnant", "TARGET_CEILING_HIT target=TFR1", use_jev=False)
    trig_id = mem.get_concept("trigger_alt_engine_research")["id"]
    assert is_concept_lit(mem, trig_id) is True

    # Lighting the inhibitor sensor vetoes the trigger!
    process_sensor_event(
        mem,
        "tool_call",
        '{"target_id": "TFR1", "engine_mode": "BINDCRAFT2_DESIGN"}',
        tool_name="open_or_update_arm",
        use_jev=False,
    )
    assert is_concept_lit(mem, trig_id) is False

    # Turn off inhibitor -> trigger fires and emits deduplicated ENGINE_TRIAL agenda
    inhib_id = mem.get_concept("sensor_alt_engine_active")["id"]
    mem.set_active(inhib_id, False)
    fired2 = evaluate_policy_triggers(mem, {"target_id": "TFR1"}, ignore_cooldown=True)
    alt = [f for f in fired2 if f["name"] == "trigger_alt_engine_research"]
    assert len(alt) == 1 and alt[0]["agenda"]["agenda_type"] == "ENGINE_TRIAL"

    # Second fire for same source_concept + target_id deduplicates into single OPEN agenda
    evaluate_policy_triggers(mem, {"target_id": "TFR1"}, ignore_cooldown=True)
    open_ags = [a for a in mem.list_agendas(status="OPEN") if a["source_concept"] == "trigger_alt_engine_research"]
    assert len(open_ags) == 1

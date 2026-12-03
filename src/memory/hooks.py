"""Horon redstone logic-circuit evaluator for Pi tool_call guards and event sensors."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import re
from typing import Any, Callable

from .jev import JevConfig, JevUnavailableError, ask_yes_no
from .store import MemoryStore


def is_concept_lit(store: MemoryStore, concept_id: int, *, _visited: set[int] | None = None) -> bool:
    """Recursively evaluate Horon logic circuit (AND/OR/CHAIN + inhibitions veto)."""
    visited = set(_visited or ())
    if concept_id in visited:
        return False
    visited.add(concept_id)

    with closing(store._connect()) as db:
        row = db.execute(
            "SELECT id, role, status, is_active, activation_type, pending_approval FROM concepts WHERE id=?",
            (concept_id,),
        ).fetchone()
        if not row or row["status"] != "active" or int(row["pending_approval"] or 0) == 1:
            return False
        role = str(row["role"])
        if role == "plain":
            return False
        if role == "sensor":
            return bool(row["is_active"])

        # Inhibition edges: any active inhibitor vetoes the logic/guard/trigger node immediately
        inh_rows = db.execute("SELECT inhibitor_concept_id FROM inhibitions WHERE target_concept_id=?", (concept_id,)).fetchall()
        for ir in inh_rows:
            if is_concept_lit(store, int(ir["inhibitor_concept_id"]), _visited=visited):
                return False

        mem_rows = db.execute(
            "SELECT member_concept_id FROM compose_members WHERE parent_concept_id=? ORDER BY order_index ASC",
            (concept_id,),
        ).fetchall()
        if not mem_rows:
            # Guards arm by default (unless inhibited); policy triggers require explicit upstream members or is_active=1
            return role == "guard" or bool(row["is_active"])

        states = [is_concept_lit(store, int(mr["member_concept_id"]), _visited=visited) for mr in mem_rows]
        act = str(row["activation_type"] or "AND").upper()
        if act == "OR":
            return any(states)
        return all(states)


def _tool_matches(pattern_spec: str, tool_name: str) -> bool:
    if not pattern_spec or pattern_spec == "*":
        return True
    parts = [p.strip().lower() for p in pattern_spec.split("|") if p.strip()]
    tn = tool_name.strip().lower()
    return any(tn == p or tn.endswith(f"__{p}") or tn.endswith(f"_{p}") for p in parts)


def evaluate_tool_guard(
    store: MemoryStore,
    tool_name: str,
    args_obj: dict[str, Any] | str,
) -> dict[str, Any]:
    """Fast (<20 ms) PreToolUse Horon guard check for Pi extension & MCP server."""
    args_text = args_obj if isinstance(args_obj, str) else json.dumps(args_obj or {}, ensure_ascii=False, sort_keys=True)
    with closing(store._connect()) as db:
        guards = db.execute(
            """
            SELECT tg.tool, tg.args_pattern, tg.action, c.id, c.name, c.when_to_read, c.content
            FROM tool_guards tg
            JOIN concepts c ON c.id = tg.guard_concept_id
            WHERE c.status='active' AND c.role='guard' AND c.pending_approval=0
            """
        ).fetchall()

    triggered: list[dict[str, Any]] = []
    highest = "allow"
    for g in guards:
        if not _tool_matches(str(g["tool"]), tool_name):
            continue
        try:
            if not re.search(str(g["args_pattern"]), args_text, flags=re.IGNORECASE):
                continue
        except re.error:
            continue
        cid = int(g["id"])
        if not is_concept_lit(store, cid):
            continue
        action = str(g["action"] or "block")
        entry = {
            "concept_id": cid,
            "name": str(g["name"]),
            "action": action,
            "when_to_read": str(g["when_to_read"]),
            "reason": str(g["content"]),
        }
        triggered.append(entry)
        if action == "block":
            highest = "block"
        elif action == "warn" and highest != "block":
            highest = "warn"

        with store.transaction() as db:
            db.execute("UPDATE concepts SET block_count = block_count + 1 WHERE id=?", (cid,))
        store.log_hook_event(
            "tool_call",
            action.upper(),
            f"{g['name']}: {args_text[:240]}",
            tool=tool_name,
            concept_id=cid,
        )

    return {
        "decision": highest,
        "tool": tool_name,
        "guards": triggered,
    }


def process_sensor_event(
    store: MemoryStore,
    event_type: str,
    text_payload: str,
    *,
    tool_name: str | None = None,
    jev_cfg: JevConfig | None = None,
    use_jev: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate passive Horon sensor_hooks on tool results, user messages, or settled evaluations."""
    with closing(store._connect()) as db:
        hooks = db.execute(
            """
            SELECT sh.sensor_concept_id, sh.tool, sh.match_pattern, sh.jev_question, sh.jev_threshold, c.name
            FROM sensor_hooks sh
            JOIN concepts c ON c.id = sh.sensor_concept_id
            WHERE sh.event_type=? AND c.status='active' AND c.role='sensor'
            """,
            (event_type,),
        ).fetchall()

    lit: list[dict[str, Any]] = []
    for h in hooks:
        if h["tool"] and tool_name and not _tool_matches(str(h["tool"]), tool_name):
            continue
        try:
            if not re.search(str(h["match_pattern"]), text_payload, flags=re.IGNORECASE):
                continue
        except re.error:
            continue
        jev_prob: float | None = None
        if h["jev_question"] and use_jev and jev_cfg is not None and jev_cfg.enabled:
            try:
                jev_prob = ask_yes_no(text_payload[:1200], str(h["jev_question"]), jev_cfg)
                if jev_prob < float(h["jev_threshold"] or 0.6):
                    continue
            except JevUnavailableError:
                pass
        cid = int(h["sensor_concept_id"])
        store.set_active(cid, True)
        store.log_hook_event(
            event_type,
            "SENSED",
            f"lit sensor {h['name']}" + (f" (jev={jev_prob:.2f})" if jev_prob is not None else ""),
            tool=tool_name,
            concept_id=cid,
        )
        lit.append({"concept_id": cid, "name": str(h["name"]), "jev_prob": jev_prob})
    return lit


def reset_sensors(store: MemoryStore, *, lifespan: str = "turn") -> int:
    """Turn off ephemeral Horon sensors at turn or session boundaries."""
    with store.transaction() as db:
        cur = db.execute(
            "UPDATE concepts SET is_active=0 WHERE role='sensor' AND lifespan=? AND is_active=1",
            (lifespan,),
        )
        return int(cur.rowcount or 0)


def _in_cooldown(last_fired_at: str | None, cooldown_hours: float) -> bool:
    if not last_fired_at or cooldown_hours <= 0:
        return False
    try:
        ts = datetime.fromisoformat(last_fired_at.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - ts) < timedelta(hours=float(cooldown_hours))
    except ValueError:
        return False


def evaluate_policy_triggers(
    store: MemoryStore,
    context: dict[str, Any] | None = None,
    *,
    policy_adjust_fn: Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None,
    ignore_cooldown: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate Horon role='trigger' neuro-symbolic RSI policy effectors.

    When upstream sensor/logic circuits light up (and no inhibitor vetoes them),
    either applies bounded low-risk policy calibrations (with post_commit snapshot)
    or emits high-leverage Research Agendas + pre_approval review proposals for Pi / human steering.
    """
    ctx = dict(context or {})
    with closing(store._connect()) as db:
        rows = db.execute(
            """
            SELECT pt.trigger_concept_id, pt.action_type, pt.action_payload_json,
                   pt.cooldown_hours, pt.last_fired_at, pt.requires_approval,
                   c.name, c.target_id, c.when_to_read, c.content, c.kb_path
            FROM policy_triggers pt
            JOIN concepts c ON c.id = pt.trigger_concept_id
            WHERE c.status='active' AND c.role='trigger' AND c.pending_approval=0
            ORDER BY c.id ASC
            """
        ).fetchall()

    fired: list[dict[str, Any]] = []
    for r in rows:
        cid = int(r["trigger_concept_id"])
        if not ignore_cooldown and _in_cooldown(r["last_fired_at"], float(r["cooldown_hours"] or 0.0)):
            continue
        if not is_concept_lit(store, cid):
            continue

        action_type = str(r["action_type"])
        payload = json.loads(r["action_payload_json"] or "{}")
        requires_approval = bool(r["requires_approval"])
        target_id = ctx.get("target_id") or r["target_id"] or payload.get("target_id")
        merged_payload = {**payload, "context": ctx}

        store.mark_trigger_fired(cid)
        outcome: dict[str, Any] = {
            "concept_id": cid,
            "name": str(r["name"]),
            "action_type": action_type,
            "target_id": target_id,
            "requires_approval": requires_approval,
        }

        if not requires_approval and policy_adjust_fn is not None and action_type in {"ADJUST_GEN_EVAL_RATIO", "PROMOTE_EXPLORE_SHARE"}:
            adj = policy_adjust_fn(action_type, merged_payload, ctx)
            outcome["applied"] = True
            outcome["policy_change"] = adj
        else:
            agenda_type_map = {
                "PROPOSE_ENGINE_SWITCH": "ENGINE_TRIAL",
                "WAKE_RESEARCH_SURVEY": "LITERATURE_SURVEY",
                "TRIGGER_L3B_SANDBOX": "L3B_PATCH",
                "ADJUST_GEN_EVAL_RATIO": "STRATEGY_SHIFT",
                "PROMOTE_EXPLORE_SHARE": "STRATEGY_SHIFT",
            }
            summary = str(payload.get("summary") or r["content"] or r["when_to_read"] or r["name"])
            if target_id and str(target_id) not in summary:
                summary = f"[{target_id}] {summary}"
            agenda = store.create_agenda(
                source_concept=str(r["name"]),
                target_id=str(target_id) if target_id else None,
                agenda_type=agenda_type_map.get(action_type, "STRATEGY_SHIFT"),
                priority=float(payload.get("priority", 1.5)),
                summary=summary[:400],
                payload=merged_payload,
                wiki_ref=str(r["kb_path"] or "") or None,
            )
            outcome["applied"] = False
            outcome["agenda"] = agenda

        store.log_hook_event(
            "policy_trigger",
            "FIRED",
            f"{r['name']} ({action_type}) target={target_id or 'ALL'}",
            concept_id=cid,
        )
        fired.append(outcome)

    return fired

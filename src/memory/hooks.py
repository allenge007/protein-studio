"""Horon redstone logic-circuit evaluator for Pi tool_call guards and event sensors."""
from __future__ import annotations

from contextlib import closing
import json
import re
from typing import Any

from .jev import JevConfig, JevUnavailableError, ask_yes_no
from .store import MemoryStore


def is_concept_lit(store: MemoryStore, concept_id: int, *, _visited: set[int] | None = None) -> bool:
    """Recursively evaluate Horon logic circuit (AND/OR/CHAIN + inhibitions veto)."""
    visited = set(_visited or ())
    if concept_id in visited:
        return False
    visited.add(concept_id)

    with closing(store._connect()) as db:
        row = db.execute("SELECT id, role, status, is_active, activation_type FROM concepts WHERE id=?", (concept_id,)).fetchone()
        if not row or row["status"] != "active":
            return False
        role = str(row["role"])
        if role == "plain":
            return False
        if role == "sensor":
            return bool(row["is_active"])

        # Inhibition edges: any active inhibitor vetoes the logic/guard node immediately
        inh_rows = db.execute("SELECT inhibitor_concept_id FROM inhibitions WHERE target_concept_id=?", (concept_id,)).fetchall()
        for ir in inh_rows:
            if is_concept_lit(store, int(ir["inhibitor_concept_id"]), _visited=visited):
                return False

        mem_rows = db.execute(
            "SELECT member_concept_id FROM compose_members WHERE parent_concept_id=? ORDER BY order_index ASC",
            (concept_id,),
        ).fetchall()
        if not mem_rows:
            # A standalone guard without upstream members is armed by default (unless inhibited above)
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
            WHERE c.status='active' AND c.role='guard'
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

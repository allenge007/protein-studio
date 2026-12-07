"""Multi-metric verifiable RSI: L3a dynamic policy & Horon reflex, L3b sandboxed archive & Review Commit."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.store import FlywheelStore
from src.memory.store import MemoryStore

from .archive import (
    apply_archived_patch,
    ensure_archive_schema,
    get_proposal,
    list_archive,
    record_evolution_proposal,
    update_proposal,
)
from .offline import evaluate_offline_rsi_triggers, evaluate_pareto_ab, run_sandboxed_rsi_experiment
from .online import (
    calibrate_vram_budgets,
    collect_telemetry_snapshot,
    detect_and_retire_converged_arms,
    reallocate_ucb_priorities,
    run_online_rsi_cycle,
)
from .policy import (
    DEFAULT_STRATEGY_POLICY,
    apply_or_stage_policy_shift,
    clamp_policy,
    load_strategy_policy,
    save_strategy_policy,
)


def resolve_review_approve(
    project_root: Path,
    store: FlywheelStore,
    memory: MemoryStore,
    snapshot_id: int | None = None,
    *,
    approve_all: bool = False,
    exclude_pre_approval: bool = False,
    git_commit_l3b: bool = False,
) -> dict[str, Any]:
    """Approve & commit pending Horon concepts, strategy policy shifts, or verified L3b proposals."""
    def _apply(snap: dict[str, Any]) -> dict[str, Any] | None:
        et = snap["entity_type"]
        if et == "policy":
            saved = save_strategy_policy(store, snap["after"])
            return {"policy": saved}
        if et == "l3b_patch":
            pid = str(snap["entity_key"])
            return apply_archived_patch(project_root, store, pid, git_commit=git_commit_l3b)
        return None

    return memory.approve_review(
        snapshot_id,
        approve_all=approve_all,
        exclude_pre_approval=exclude_pre_approval,
        apply_callback=_apply,
    )


def resolve_review_rollback(
    store: FlywheelStore,
    memory: MemoryStore,
    snapshot_id: int,
) -> dict[str, Any]:
    """Rollback or reject a pending review snapshot across concepts, strategy policy, or L3b archive."""
    def _rollback(snap: dict[str, Any]) -> dict[str, Any] | None:
        et = snap["entity_type"]
        if et == "policy" and snap.get("before"):
            saved = save_strategy_policy(store, snap["before"])
            return {"restored_policy": saved}
        if et == "l3b_patch":
            pid = str(snap["entity_key"])
            status = "REJECTED" if snap["review_mode"] == "pre_approval" else "ROLLED_BACK"
            return {"proposal": update_proposal(store, pid, status=status)}
        return None

    return memory.rollback_review(snapshot_id, rollback_callback=_rollback)


__all__ = [
    "DEFAULT_STRATEGY_POLICY",
    "apply_archived_patch",
    "apply_or_stage_policy_shift",
    "calibrate_vram_budgets",
    "clamp_policy",
    "collect_telemetry_snapshot",
    "detect_and_retire_converged_arms",
    "ensure_archive_schema",
    "evaluate_offline_rsi_triggers",
    "evaluate_pareto_ab",
    "get_proposal",
    "list_archive",
    "load_strategy_policy",
    "reallocate_ucb_priorities",
    "record_evolution_proposal",
    "resolve_review_approve",
    "resolve_review_rollback",
    "run_online_rsi_cycle",
    "run_sandboxed_rsi_experiment",
    "save_strategy_policy",
    "update_proposal",
]

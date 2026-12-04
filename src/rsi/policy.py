"""Dynamic RSI strategy policy (gen:eval slot ratio, explore share, multi-engine weights) with Review Commit."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.core.store import FlywheelStore
from src.worker.engine_registry import ENGINE_CATALOG, normalize_engine_mode

POLICY_FLAG_KEY = "strategy_policy"

DEFAULT_STRATEGY_POLICY: dict[str, Any] = {
    "gen_eval_slot_ratio": 0.40,
    "explore_share": 0.25,
    "ucb_c": 0.85,
    "cluster_cap_frac": 0.40,
    "noise_band": 0.008,
    "stagnant_limit": 2,
    "promote_min_ipsae": 0.55,
    "target_shard_minutes": 25.0,
    "default_arm_max_rounds": 4,
    "engine_weights": {
        "PARTIAL_DIFFUSION": 1.00,
        "LOCAL_CDR_EVOLVE": 0.90,
        "BINDCRAFT2_DESIGN": 0.85,
        "PPIFLOW_GEN": 0.80,
        "POINT_POLISH": 0.75,
        "BREADTH_DE_NOVO": 0.70,
    },
}


def clamp_policy(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and clamp a strategy policy into safe scientific operating bounds."""
    out = deepcopy(DEFAULT_STRATEGY_POLICY)
    if not isinstance(raw, dict):
        return out
    if raw.get("gen_eval_slot_ratio") is not None:
        out["gen_eval_slot_ratio"] = round(max(0.15, min(0.80, float(raw["gen_eval_slot_ratio"]))), 3)
    if raw.get("explore_share") is not None:
        out["explore_share"] = round(max(0.10, min(0.60, float(raw["explore_share"]))), 3)
    if raw.get("ucb_c") is not None:
        out["ucb_c"] = round(max(0.20, min(2.50, float(raw["ucb_c"]))), 3)
    if raw.get("cluster_cap_frac") is not None:
        out["cluster_cap_frac"] = round(max(0.20, min(0.75, float(raw["cluster_cap_frac"]))), 3)
    if raw.get("noise_band") is not None:
        # Never allow noise_band below empirically verified 0.008 floor
        out["noise_band"] = round(max(0.008, min(0.05, float(raw["noise_band"]))), 4)
    if raw.get("stagnant_limit") is not None:
        out["stagnant_limit"] = max(2, min(6, int(raw["stagnant_limit"])))
    if raw.get("promote_min_ipsae") is not None:
        out["promote_min_ipsae"] = round(max(0.35, min(0.85, float(raw["promote_min_ipsae"]))), 3)
    if raw.get("target_shard_minutes") is not None:
        out["target_shard_minutes"] = round(max(5.0, min(120.0, float(raw["target_shard_minutes"]))), 1)
    if raw.get("default_arm_max_rounds") is not None:
        out["default_arm_max_rounds"] = max(2, min(8, int(raw["default_arm_max_rounds"])))

    ew = raw.get("engine_weights")
    if isinstance(ew, dict):
        merged = dict(out["engine_weights"])
        for k, v in ew.items():
            nm = normalize_engine_mode(k)
            if nm in ENGINE_CATALOG:
                merged[nm] = round(max(0.0, min(2.0, float(v))), 3)
        out["engine_weights"] = merged
    return out


def load_strategy_policy(store: FlywheelStore) -> dict[str, Any]:
    saved = store.get_flag(POLICY_FLAG_KEY)
    return clamp_policy(saved if isinstance(saved, dict) else {})


def save_strategy_policy(store: FlywheelStore, policy: dict[str, Any]) -> dict[str, Any]:
    clean = clamp_policy(policy)
    store.set_flag(POLICY_FLAG_KEY, clean)
    return clean


def _is_major_policy_shift(before: dict[str, Any], after: dict[str, Any]) -> bool:
    if abs(float(after["gen_eval_slot_ratio"]) - float(before["gen_eval_slot_ratio"])) > 0.15 + 1e-6:
        return True
    if abs(float(after["explore_share"]) - float(before["explore_share"])) > 0.12 + 1e-6:
        return True
    b_ew = before.get("engine_weights") or {}
    a_ew = after.get("engine_weights") or {}
    for k in set(b_ew) | set(a_ew):
        bv = float(b_ew.get(k, 0.0))
        av = float(a_ew.get(k, 0.0))
        # Enabling a previously disabled engine or disabling an active engine requires approval
        if (bv == 0.0) != (av == 0.0) or abs(av - bv) > 0.35 + 1e-6:
            return True
    return False


def apply_or_stage_policy_shift(
    store: FlywheelStore,
    patch: dict[str, Any],
    *,
    memory_store: Any | None = None,
    rationale: str = "",
    trigger_metric: str = "strategy_policy",
    require_approval: bool | None = None,
    wiki_ref: str | None = None,
) -> dict[str, Any]:
    """Apply bounded policy shifts immediately (Horon Post-Commit + 1-click Rollback), or stage if require_approval=True."""
    before = load_strategy_policy(store)
    merged = deepcopy(before)
    for k, v in (patch or {}).items():
        if k == "engine_weights" and isinstance(v, dict):
            ew = dict(merged.get("engine_weights") or {})
            for ek, ev in v.items():
                ew[normalize_engine_mode(ek)] = ev
            merged["engine_weights"] = ew
        else:
            merged[k] = v
    after = clamp_policy(merged)
    if after == before:
        return {"changed": False, "applied": False, "policy": before, "review": None}

    needs_approval = bool(require_approval)

    review_snap = None
    if needs_approval:
        if memory_store is not None:
            review_snap = memory_store.record_review_snapshot(
                entity_type="policy",
                entity_key=POLICY_FLAG_KEY,
                action_kind="update",
                review_mode="pre_approval",
                title=f"策略演进提案 ({trigger_metric})",
                before=before,
                after=after,
                rationale=rationale or "Major strategy/engine mix shift staged for human approval",
                evidence={"trigger_metric": trigger_metric},
                wiki_ref=wiki_ref,
            )
        return {"changed": True, "applied": False, "policy": before, "proposed_policy": after, "review": review_snap}

    saved = save_strategy_policy(store, after)
    store.record_rsi_event(
        layer="L3A_ONLINE",
        target_id=None,
        trigger_metric=trigger_metric,
        before=before,
        after=saved,
        verification_status="APPLIED",
    )
    if memory_store is not None:
        review_snap = memory_store.record_review_snapshot(
            entity_type="policy",
            entity_key=POLICY_FLAG_KEY,
            action_kind="update",
            review_mode="post_commit",
            title=f"动态策略微调 ({trigger_metric})",
            before=before,
            after=saved,
            rationale=rationale or "Bounded online gen:eval / engine bandit adjustment",
            evidence={"trigger_metric": trigger_metric},
            wiki_ref=wiki_ref,
        )
    return {"changed": True, "applied": True, "policy": saved, "review": review_snap}

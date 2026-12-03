"""Unified multi-engine protein design registry and empirical engine scorecard telemetry."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

from src.core.store import FlywheelStore


@dataclass(frozen=True)
class EngineSpec:
    mode: str
    display_name: str
    job_kind: str
    environment: str
    compute_stage: str  # "gen" | "eval"
    default_vram_gb: float
    molecule_types: tuple[str, ...]
    role_summary: str
    kb_path: str


ENGINE_CATALOG: dict[str, EngineSpec] = {
    "BREADTH_DE_NOVO": EngineSpec(
        mode="BREADTH_DE_NOVO",
        display_name="RFD4 De Novo + MPNN",
        job_kind="RFD4_DENOVO_GEN",
        environment="env_rfd4",
        compute_stage="gen",
        default_vram_gb=6.0,
        molecule_types=("VHH", "minibinder"),
        role_summary="De novo backbone exploration (9 MPNN/backbone) to expand MAP-Elites cluster diversity.",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
    ),
    "PARTIAL_DIFFUSION": EngineSpec(
        mode="PARTIAL_DIFFUSION",
        display_name="RFD4 Partial Diffusion",
        job_kind="RFD4_PARTIAL_GEN",
        environment="env_rfd4",
        compute_stage="gen",
        default_vram_gb=5.5,
        molecule_types=("VHH", "minibinder"),
        role_summary="Primary Track A refinement (t=0.03/0.05) from refolded complex CIF + 6-9 MPNN.",
        kb_path="04_models_and_recipes/RFD4_Partial_Diffusion.md",
    ),
    "LOCAL_CDR_EVOLVE": EngineSpec(
        mode="LOCAL_CDR_EVOLVE",
        display_name="PAE-Guided 6-Site CDR",
        job_kind="ESMFOLD2_SCORE",
        environment="env_esmfold2_full",
        compute_stage="eval",
        default_vram_gb=18.0,
        molecule_types=("VHH",),
        role_summary="Track B local affinity maturation (0.35-0.65 ipSAE) over 6 high-PAE CDR sites.",
        kb_path="04_models_and_recipes/Local_CDR_Evolve.md",
    ),
    "BINDCRAFT2_DESIGN": EngineSpec(
        mode="BINDCRAFT2_DESIGN",
        display_name="BindCraft2 Hallucination",
        job_kind="BINDCRAFT2_GEN",
        environment="env_bindcraft2",
        compute_stage="gen",
        default_vram_gb=14.0,
        molecule_types=("VHH", "minibinder"),
        role_summary="End-to-end differentiable binder hallucination complementary to RFD4 on flat/difficult epitopes.",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
    ),
    "PPIFLOW_GEN": EngineSpec(
        mode="PPIFLOW_GEN",
        display_name="PPIFlow Flow-Matching",
        job_kind="PPIFLOW_GEN",
        environment="env_ppiflow",
        compute_stage="gen",
        default_vram_gb=12.0,
        molecule_types=("VHH", "minibinder"),
        role_summary="Flow-matching backbone & CDR generation with an independent structural prior from diffusion.",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
    ),
    "POINT_POLISH": EngineSpec(
        mode="POINT_POLISH",
        display_name="Interface Point Polish",
        job_kind="ESMFOLD2_SCORE",
        environment="env_esmfold2_full",
        compute_stage="eval",
        default_vram_gb=18.0,
        molecule_types=("VHH", "minibinder"),
        role_summary="Low-cost deterministic 1-2 point interface scan for high-score (>= 0.55) precision polishing.",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
    ),
}

ENGINE_ALIASES: dict[str, str] = {
    "CDR_EVOLUTION": "LOCAL_CDR_EVOLVE",
    "BINDCRAFT2": "BINDCRAFT2_DESIGN",
    "PPIFLOW": "PPIFLOW_GEN",
}

VALID_ENGINE_MODES: set[str] = set(ENGINE_CATALOG) | set(ENGINE_ALIASES)

EVAL_JOB_KINDS: frozenset[str] = frozenset({"ESMFOLD2_SCORE", "STABILITY_5SEED"})
GEN_JOB_KINDS: frozenset[str] = frozenset({
    "RFD4_PARTIAL_GEN",
    "RFD4_DENOVO_GEN",
    "PROTEINMPNN_DESIGN",
    "BINDCRAFT2_GEN",
    "PPIFLOW_GEN",
})


def normalize_engine_mode(mode: str) -> str:
    m = str(mode or "").strip().upper()
    return ENGINE_ALIASES.get(m, m)


def get_engine_spec(mode: str) -> EngineSpec | None:
    return ENGINE_CATALOG.get(normalize_engine_mode(mode))


def is_eval_job_kind(kind: str | None) -> bool:
    k = str(kind or "").strip().upper()
    if k in EVAL_JOB_KINDS:
        return True
    if k in GEN_JOB_KINDS:
        return False
    return "ESMFOLD" in k or "STABILITY" in k or "SCORE" in k


def list_registered_engines() -> list[dict[str, Any]]:
    return [
        {
            "mode": s.mode,
            "display_name": s.display_name,
            "job_kind": s.job_kind,
            "environment": s.environment,
            "compute_stage": s.compute_stage,
            "default_vram_gb": s.default_vram_gb,
            "molecule_types": list(s.molecule_types),
            "role_summary": s.role_summary,
            "kb_path": s.kb_path,
        }
        for s in ENGINE_CATALOG.values()
    ]


def compute_engine_scorecards(store: FlywheelStore) -> list[dict[str, Any]]:
    """Aggregate empirical performance per engine mode across arms, candidates, and official predictions."""
    arms = store.query_all(
        """
        SELECT a.arm_id, a.target_id, a.engine_mode, a.status, a.round_idx,
               a.best_floor_score, a.best_single_score, a.gpu_hours_spent, t.ctrl_ipsae_min
        FROM arms a
        JOIN targets t ON t.target_id = a.target_id
        """
    )
    cand_rows = store.query_all(
        """
        SELECT a.engine_mode,
               COUNT(DISTINCT c.candidate_id) AS n_candidates,
               SUM(CASE WHEN c.retention_tier='L0_KEEP' THEN 1 ELSE 0 END) AS n_l0,
               SUM(CASE WHEN c.diagnostic_sig IN ('NO_CONTACT','CLASH_LOW_CONF','UNFOLDED_DOMAIN','INTERFACE_SLIP') THEN 1 ELSE 0 END) AS n_fail_sig
        FROM candidates c
        JOIN arms a ON a.arm_id = c.arm_id
        GROUP BY a.engine_mode
        """
    )
    pred_rows = store.query_all(
        """
        SELECT a.engine_mode,
               COUNT(p.prediction_id) AS n_preds,
               AVG(p.ipsae_min) AS avg_ipsae,
               MAX(p.ipsae_min) AS max_ipsae,
               SUM(CASE WHEN p.ipsae_min >= 0.55 THEN 1 ELSE 0 END) AS n_strong_hits
        FROM predictions p
        JOIN candidates c ON c.candidate_id = p.candidate_id
        JOIN arms a ON a.arm_id = c.arm_id
        WHERE p.ipsae_min IS NOT NULL
        GROUP BY a.engine_mode
        """
    )

    cand_by_mode: dict[str, dict[str, int]] = {}
    for r in cand_rows:
        m = normalize_engine_mode(r["engine_mode"])
        slot = cand_by_mode.setdefault(m, {"n_candidates": 0, "n_l0": 0, "n_fail_sig": 0})
        slot["n_candidates"] += int(r["n_candidates"] or 0)
        slot["n_l0"] += int(r["n_l0"] or 0)
        slot["n_fail_sig"] += int(r["n_fail_sig"] or 0)

    pred_by_mode: dict[str, dict[str, Any]] = {}
    for r in pred_rows:
        m = normalize_engine_mode(r["engine_mode"])
        prev = pred_by_mode.get(m)
        cnt = int(r["n_preds"] or 0)
        if prev is None:
            pred_by_mode[m] = {
                "n_preds": cnt,
                "sum_ipsae": float(r["avg_ipsae"] or 0.0) * cnt,
                "max_ipsae": float(r["max_ipsae"] or 0.0),
                "n_strong_hits": int(r["n_strong_hits"] or 0),
            }
        else:
            prev["n_preds"] += cnt
            prev["sum_ipsae"] += float(r["avg_ipsae"] or 0.0) * cnt
            prev["max_ipsae"] = max(prev["max_ipsae"], float(r["max_ipsae"] or 0.0))
            prev["n_strong_hits"] += int(r["n_strong_hits"] or 0)

    arm_agg: dict[str, dict[str, Any]] = {}
    for a in arms:
        m = normalize_engine_mode(a["engine_mode"])
        slot = arm_agg.setdefault(
            m,
            {"active_arms": 0, "total_arms": 0, "gpu_hours": 0.0, "norm_scores": [], "targets": set()},
        )
        slot["total_arms"] += 1
        if a["status"] == "ACTIVE":
            slot["active_arms"] += 1
        slot["gpu_hours"] += float(a["gpu_hours_spent"] or 0.0)
        slot["targets"].add(str(a["target_id"]))
        best = a["best_floor_score"] if a["best_floor_score"] is not None else a["best_single_score"]
        ctrl = float(a["ctrl_ipsae_min"] or 0.5)
        if best is not None:
            slot["norm_scores"].append(float(best) / max(0.1, ctrl))

    cards: list[dict[str, Any]] = []
    for mode, spec in ENGINE_CATALOG.items():
        aa = arm_agg.get(mode, {"active_arms": 0, "total_arms": 0, "gpu_hours": 0.0, "norm_scores": [], "targets": set()})
        cc = cand_by_mode.get(mode, {"n_candidates": 0, "n_l0": 0, "n_fail_sig": 0})
        pp = pred_by_mode.get(mode, {"n_preds": 0, "sum_ipsae": 0.0, "max_ipsae": None, "n_strong_hits": 0})
        n_cands = cc["n_candidates"]
        n_preds = pp["n_preds"]
        avg_ipsae = round(pp["sum_ipsae"] / n_preds, 4) if n_preds else None
        fail_rate = round(cc["n_fail_sig"] / n_cands, 3) if n_cands else 0.0
        mean_norm = round(sum(aa["norm_scores"]) / len(aa["norm_scores"]), 3) if aa["norm_scores"] else None
        gpu_h = round(aa["gpu_hours"], 3)
        efficiency = round((mean_norm or 0.0) / max(0.25, gpu_h), 3) if aa["norm_scores"] else None
        cards.append({
            "mode": mode,
            "display_name": spec.display_name,
            "compute_stage": spec.compute_stage,
            "environment": spec.environment,
            "molecule_types": list(spec.molecule_types),
            "active_arms": aa["active_arms"],
            "total_arms": aa["total_arms"],
            "targets_covered": sorted(aa["targets"]),
            "candidates": n_cands,
            "l0_keep": cc["n_l0"],
            "predictions": n_preds,
            "strong_hits": pp["n_strong_hits"],
            "avg_ipsae": avg_ipsae,
            "max_ipsae": round(pp["max_ipsae"], 4) if pp["max_ipsae"] is not None else None,
            "fail_sig_rate": fail_rate,
            "gpu_hours": gpu_h,
            "ctrl_norm_mean": mean_norm,
            "efficiency_per_gpu_h": efficiency,
            "kb_path": spec.kb_path,
        })
    return cards

"""Multi-engine scientific work generator: parent selection, PointPolish, LocalCDR, PartialDiffusion, De Novo, BindCraft2, PPIFlow."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from src.core.store import FlywheelStore
from src.science.generators.local_cdr_evolve import (
    generate_round_variants,
    is_eligible_for_local_cdr_evolve,
    select_editable_cdr_sites,
)
from src.science.generators.rfd4 import resolve_vhh_cdr_positions
from src.worker.staging import (
    _VHH_FRAMEWORK_ROTATION,
    _load_pae_plddt_and_tokens,
    run_t0_checks,
)


class DualEngineWorkGenerator:
    """Produces Track A (RFD4 Partial Diffusion) & Track B (Local 6-Site CDR Evolution) batches."""

    def __init__(self, project_root: Path | None = None):
        self.project_root = Path(project_root).resolve() if project_root else None

    def _resolve_asset(self, raw_path: str | Path | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.is_file():
            return p
        if not p.is_absolute() and self.project_root is not None:
            cand = self.project_root / p
            if cand.is_file():
                return cand
        return None

    def _select_parent_candidate(
        self,
        store: FlywheelStore,
        target_id: str,
        *,
        arm_id: str,
        round_idx: int,
        recipe: dict[str, Any],
        min_ipsae: float = 0.0,
        max_ipsae: float | None = None,
        require_cif: bool = False,
        require_pae: bool = False,
    ) -> tuple[dict[str, Any], float, Path | None, Path | None] | None:
        """Select a verified parent candidate, ranking 5-seed champions above 1-seed spikes and rotating across diverse elites."""
        explicit_cid = str(recipe.get("parent_candidate_id") or "").strip()
        if explicit_cid:
            rows = store.query_all(
                """
                SELECT c.*, COUNT(DISTINCT p.seed) AS n_seeds,
                       AVG(p.ipsae_min) AS ipsae_mean,
                       MIN(p.ipsae_min) AS ipsae_worst,
                       MAX(p.ipsae_min) AS ipsae_best
                FROM candidates c
                LEFT JOIN predictions p ON c.candidate_id = p.candidate_id AND p.ipsae_min IS NOT NULL
                WHERE c.candidate_id=?
                GROUP BY c.candidate_id
                """,
                (explicit_cid,),
            )
            if rows:
                c = rows[0]
                sc = float(c["ipsae_worst"] if c.get("ipsae_worst") is not None else (c.get("ipsae_mean") or recipe.get("parent_ipsae_min") or 0.0))
                cp = self._resolve_asset(c.get("cif_relpath") or recipe.get("parent_cif"))
                pp = self._resolve_asset(c.get("pae_u8_relpath") or recipe.get("parent_confidence_npz"))
                if (not require_cif or cp is not None) and (not require_pae or pp is not None):
                    return c, sc, cp, pp

        top = store.top_candidates(target_id, limit=60, prefer_verified_5seed=True)
        eligible: list[tuple[dict[str, Any], float, Path | None, Path | None]] = []
        seen_seq: set[str] = set()
        for c in top:
            seq_key = str(c.get("seq_sha256") or c.get("sequence") or c.get("candidate_id") or "")
            if seq_key in seen_seq:
                continue
            sc = float(c["ipsae_worst"] if c.get("ipsae_worst") is not None else (c.get("ipsae_mean") or 0.0))
            if sc < min_ipsae:
                continue
            if max_ipsae is not None and sc > max_ipsae:
                continue
            cp = self._resolve_asset(c.get("cif_relpath"))
            pp = self._resolve_asset(c.get("pae_u8_relpath"))
            if require_cif and cp is None:
                continue
            if require_pae and pp is None:
                continue
            seen_seq.add(seq_key)
            eligible.append((c, sc, cp, pp))

        if not eligible:
            return None

        # Prefer candidates with CIF on disk even when require_cif=False (enables structure-guided PointPolish)
        if not require_cif:
            with_cif = [item for item in eligible if item[2] is not None]
            if with_cif:
                eligible = with_cif

        best_score = eligible[0][1]
        best_is_5seed = int(eligible[0][0].get("n_seeds") or 0) >= 5
        # Build top-3 diverse verified elite pool within 0.06 of best so consecutive arms/rounds don't deadlock on 1 parent
        diverse_pool: list[tuple[dict[str, Any], float, Path | None, Path | None]] = []
        seen_clusters: set[str] = set()
        for item in eligible:
            c_row, sc, _, _ = item
            if best_is_5seed and int(c_row.get("n_seeds") or 0) < 5:
                continue
            if (best_score - sc) > 0.06:
                continue
            cid_grp = str(c_row.get("cluster_id") or c_row.get("candidate_id"))
            if cid_grp in seen_clusters:
                continue
            seen_clusters.add(cid_grp)
            diverse_pool.append(item)
            if len(diverse_pool) >= 3:
                break
        if len(diverse_pool) < 3:
            chosen_ids = {x[0]["candidate_id"] for x in diverse_pool}
            for item in eligible:
                c_row, sc, _, _ = item
                if c_row["candidate_id"] in chosen_ids:
                    continue
                if best_is_5seed and int(c_row.get("n_seeds") or 0) < 5:
                    continue
                if (best_score - sc) > 0.03:
                    continue
                diverse_pool.append(item)
                chosen_ids.add(c_row["candidate_id"])
                if len(diverse_pool) >= 3:
                    break

        pool = diverse_pool or [eligible[0]]
        if recipe.get("parent_rank") is not None:
            offset = int(recipe["parent_rank"]) % len(pool)
        elif len(pool) > 1 and "director" in str(arm_id).lower():
            offset = int(hashlib.sha256(str(arm_id).encode("utf-8")).hexdigest()[:8], 16) % len(pool)
        else:
            offset = 0
        return pool[(offset + int(round_idx)) % len(pool)]

    @staticmethod
    def _collect_beneficial_point_mutations(
        store: FlywheelStore,
        target_id: str,
        parent_cid: str,
        parent_seq: str,
        parent_score: float,
    ) -> list[dict[str, Any]]:
        """Harvest prior single-point winners on the same parent for Round 2+ combinatorial stacking."""
        rows = store.query_all(
            """
            SELECT c.sequence, MIN(p.ipsae_min) AS worst_s, AVG(p.ipsae_min) AS mean_s
            FROM candidates c
            JOIN predictions p ON c.candidate_id = p.candidate_id
            WHERE c.target_id=? AND c.parent_cid=? AND p.ipsae_min IS NOT NULL
            GROUP BY c.candidate_id
            HAVING AVG(p.ipsae_min) > ?
            ORDER BY mean_s DESC
            LIMIT 8
            """,
            (target_id, parent_cid, float(parent_score)),
        )
        beneficial: list[dict[str, Any]] = []
        seen_pos: set[int] = set()
        for r in rows:
            seq = str(r["sequence"] or "").strip().upper()
            if len(seq) != len(parent_seq):
                continue
            diffs = [(i + 1, seq[i]) for i in range(len(parent_seq)) if seq[i] != parent_seq[i]]
            if len(diffs) == 1:
                pos, aa = diffs[0]
                if pos not in seen_pos and aa != "C":
                    seen_pos.add(pos)
                    beneficial.append({"position": pos, "aa": aa})
        return beneficial

    def produce_next_batch(self, arm: dict[str, Any], store: FlywheelStore) -> dict[str, Any] | None:
        recipe = json.loads(arm.get("recipe_json") or "{}")
        round_idx = int(arm.get("round_idx") or 0)
        max_rounds = recipe.get("max_rounds")
        if max_rounds is not None and round_idx >= int(max_rounds):
            return None

        target_id = str(arm["target_id"])
        target = store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        mode = str(arm["engine_mode"]).upper()

        if mode == "BREADTH_DE_NOVO":
            batch: dict[str, Any] = {
                "kind": "RFD4_DENOVO_GEN",
                "environment": "env_rfd4",
                "requested_vram_gb": float(recipe.get("rfd4_vram_gb", 6.0)),
                "n_preds": int(recipe.get("count", 4)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 4)),
                "mpnn_count": int(recipe.get("mpnn_count", 9)),
                "temperature": float(recipe.get("temperature", 0.15)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 9)),
            }
            if str(target["molecule_type"]).upper() == "VHH" and not recipe.get("framework"):
                fw_idx = (
                    int(hashlib.sha256(str(arm["arm_id"]).encode("utf-8")).hexdigest()[:8], 16) + round_idx
                ) % len(_VHH_FRAMEWORK_ROTATION)
                batch["framework"] = _VHH_FRAMEWORK_ROTATION[fw_idx]
            for opt_key in ("design_loops", "framework", "binder_length", "target_pdb", "recycle_strategy", "max_target_chains"):
                if recipe.get(opt_key) is not None:
                    batch[opt_key] = recipe[opt_key]
            return batch

        if mode in {"BINDCRAFT2_DESIGN", "BINDCRAFT2"}:
            bc_batch: dict[str, Any] = {
                "kind": "BINDCRAFT2_GEN",
                "environment": "env_bindcraft2",
                "requested_vram_gb": float(recipe.get("vram_gb", 12.0)),
                "n_preds": int(recipe.get("count", 2)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 2)),
                "mpnn_count": int(recipe.get("mpnn_count", 4)),
                "also_mpnn": bool(recipe.get("also_mpnn", True)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 8)),
            }
            for opt_key in ("binder_length", "max_target_residues", "min_trajectories", "max_trajectories", "min_iptm_final", "target_pdb"):
                if recipe.get(opt_key) is not None:
                    bc_batch[opt_key] = recipe[opt_key]
            return bc_batch

        if mode in {"PPIFLOW_GEN", "PPIFLOW"}:
            pf_batch: dict[str, Any] = {
                "kind": "PPIFLOW_GEN",
                "environment": "env_ppiflow",
                "requested_vram_gb": float(recipe.get("vram_gb", 6.0)),
                "n_preds": int(recipe.get("count", 4)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 4)),
                "mpnn_count": int(recipe.get("mpnn_count", 6)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 6)),
            }
            if str(target["molecule_type"]).upper() == "VHH" and not recipe.get("framework"):
                fw_idx = (
                    int(hashlib.sha256(str(arm["arm_id"]).encode("utf-8")).hexdigest()[:8], 16) + round_idx
                ) % len(_VHH_FRAMEWORK_ROTATION)
                pf_batch["framework"] = _VHH_FRAMEWORK_ROTATION[fw_idx]
            for opt_key in ("framework", "cdr_length", "samples_min_length", "samples_max_length", "max_target_residues", "target_pdb"):
                if recipe.get(opt_key) is not None:
                    pf_batch[opt_key] = recipe[opt_key]
            return pf_batch

        if mode == "POINT_POLISH":
            from src.core.clustering import resolve_cluster_id
            from src.science.generators.point_polish import (
                generate_point_polish_variants,
                select_polish_positions,
            )

            min_polish = float(recipe.get("min_ipsae", 0.50))
            picked = self._select_parent_candidate(
                store,
                target_id,
                arm_id=str(arm["arm_id"]),
                round_idx=round_idx,
                recipe=recipe,
                min_ipsae=min_polish,
                require_cif=False,
            )
            if picked is None:
                return None
            parent_c, p_ipsae, cif_p, conf_p = picked
            p_cid = str(parent_c["candidate_id"])
            p_seq = str(parent_c["sequence"]).strip().upper()
            if not p_seq:
                return None
            mol_type = str(target["molecule_type"])
            is_vhh = mol_type.upper() == "VHH"
            existing = {
                r["sequence"]
                for r in store.query_all("SELECT sequence FROM candidates WHERE target_id=?", (target_id,))
            }
            max_variants = int(recipe.get("n_variants", 4))

            # Lock VHH conserved framework strictly so PointPolish ONLY mutates CDR/interface residues
            fixed_fw: dict[str, str] = {}
            design_positions: list[int]
            if is_vhh:
                cdr_pos = sorted(
                    p for p in resolve_vhh_cdr_positions(p_seq, self.project_root)
                    if 1 <= p <= len(p_seq) and p_seq[p - 1] != "C"
                )
                if cdr_pos:
                    cdr_set = set(cdr_pos)
                    design_positions = cdr_pos
                    fixed_fw = {str(i): p_seq[i - 1] for i in range(1, len(p_seq) + 1) if i not in cdr_set}
                else:
                    design_positions = [i for i in range(27, max(28, len(p_seq) - 13)) if p_seq[i - 1] != "C"]
            else:
                design_positions = [i for i in range(1, len(p_seq) + 1) if p_seq[i - 1] != "C"]

            ranked_positions: list[int] = []
            # 1) PAE + CIF structure-guided interface weak spots (strongest signal)
            if cif_p is not None and conf_p is not None:
                try:
                    pae, plddt, tokens, chains = _load_pae_plddt_and_tokens(cif_p, conf_p, None)
                    site_plan = select_editable_cdr_sites(
                        cif_p,
                        pae,
                        plddt,
                        tokens,
                        chains,
                        p_seq,
                        molecule_type=mol_type,
                        n_sites=max(8, max_variants * 2),
                    )
                    allowed_set = set(design_positions)
                    raw_sites = list(
                        site_plan.get("targeted_sites")
                        or site_plan.get("editable_pool_positions")
                        or []
                    )
                    ranked_positions = [
                        int(pos)
                        for pos in raw_sites
                        if int(pos) in allowed_set
                    ]
                except Exception:
                    ranked_positions = []
            # 2) CIF peripheral interface contacts via gemmi NeighborSearch (3.5-7.5A, low-pLDDT first)
            if not ranked_positions and cif_p is not None:
                try:
                    ranked_positions = select_polish_positions(
                        self.project_root or cif_p.parent,
                        {"structure_path": str(cif_p)},
                        {"fixed_framework": fixed_fw, "design_positions": design_positions},
                        p_seq,
                        max_positions=max(8, max_variants * 2),
                    )
                except Exception:
                    ranked_positions = []
            if not ranked_positions:
                ranked_positions = list(design_positions)

            # Rotate starting focus across rounds while keeping top interface sites prioritized
            if len(ranked_positions) > 1 and round_idx > 0:
                shift = (round_idx * 2) % len(ranked_positions)
                ranked_positions = ranked_positions[shift:] + ranked_positions[:shift]

            beneficial = self._collect_beneficial_point_mutations(store, target_id, p_cid, p_seq, p_ipsae)
            raw_variants = generate_point_polish_variants(
                p_seq,
                ranked_positions,
                molecule_type=mol_type,
                length_range=(int(target["len_min"]), int(target["len_max"])),
                fixed_framework=fixed_fw,
                count=max(max_variants * 6, 24),
                allow_terminal_trim=(not is_vhh),
                beneficial_mutations=beneficial or None,
            )

            cand_specs = []
            for v in raw_variants:
                mut_seq = str(v["sequence"]).strip().upper()
                if mut_seq in existing:
                    continue
                ok_t0, reasons = run_t0_checks(
                    mut_seq,
                    molecule_type=mol_type,
                    len_min=int(target["len_min"]),
                    len_max=int(target["len_max"]),
                )
                label_slug = re.sub(r"[^A-Za-z0-9_+-]+", "", str(v.get("label") or "m"))[:24] or "m"
                cid = f"{arm['arm_id']}-r{round_idx + 1}-{label_slug}"
                p_cluster = resolve_cluster_id(
                    store,
                    target_id,
                    mut_seq,
                    molecule_type=mol_type,
                    parent_cid=p_cid,
                )
                store.record_candidate(
                    cid,
                    target_id=target_id,
                    arm_id=str(arm["arm_id"]),
                    parent_backbone_id=p_cid,
                    parent_cid=p_cid,
                    cluster_id=p_cluster,
                    sequence=mut_seq,
                    generation_round=round_idx + 1,
                    t0_pass=ok_t0,
                    rejection_reasons=reasons,
                    retention_tier="AUDIT_ONLY",
                )
                existing.add(mut_seq)
                if ok_t0:
                    cand_specs.append({
                        "candidate_id": cid,
                        "sequence": mut_seq,
                        "parent_backbone_id": p_cid,
                        "parent_cid": p_cid,
                        "mutations": [str(v.get("label") or "")],
                    })
                if len(cand_specs) >= max_variants:
                    break
            if not cand_specs:
                return None
            return {
                "kind": "ESMFOLD2_SCORE",
                "environment": "env_esmfold2_full",
                "requested_vram_gb": float(target["calibrated_vram_gb"] or 18.0),
                "n_preds": len(cand_specs),
                "parent_records": [{"candidate_id": p_cid, "sequence": p_seq, "ipsae_min": p_ipsae}],
                "candidates": cand_specs,
                "seeds": [42],
            }

        if mode == "PARTIAL_DIFFUSION":
            parent_cif = self._resolve_asset(recipe.get("parent_cif"))
            parent_cid_chosen = str(recipe.get("parent_candidate_id") or "").strip() or None
            if parent_cif is None:
                picked_pd = self._select_parent_candidate(
                    store,
                    target_id,
                    arm_id=str(arm["arm_id"]),
                    round_idx=round_idx,
                    recipe=recipe,
                    require_cif=True,
                )
                if picked_pd is not None:
                    parent_cid_chosen = str(picked_pd[0]["candidate_id"])
                    parent_cif = picked_pd[2]
            if parent_cif is None:
                return None
            return {
                "kind": "RFD4_PARTIAL_GEN",
                "environment": "env_rfd4",
                "requested_vram_gb": float(recipe.get("rfd4_vram_gb", 5.5)),
                "n_preds": int(recipe.get("count", 2)),
                "parent_cid": parent_cid_chosen,
                "parent_cif": str(parent_cif),
                "molecule_type": str(target["molecule_type"]),
                "partial_fraction": float(recipe.get("partial_fraction", 0.05)),
                "count": int(recipe.get("count", 2)),
                "mpnn_count": int(recipe.get("mpnn_count", 4)),
                "temperature": float(recipe.get("temperature", 0.15)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 6)),
            }

        if mode in {"LOCAL_CDR_EVOLVE", "CDR_EVOLUTION"}:
            min_ipsae = float(recipe.get("min_ipsae", 0.35))
            max_ipsae = float(recipe.get("max_ipsae", 0.65))
            survivors = list(recipe.get("survivors") or [])
            tok_p = self._resolve_asset(recipe.get("parent_token_map"))
            if survivors:
                parent = survivors[0]
                p_cid = parent["candidate_id"]
                p_seq = parent["sequence"]
                p_ipsae = float(parent["ipsae_min"])
                c_rows = store.query_all("SELECT cif_relpath, pae_u8_relpath FROM candidates WHERE candidate_id=?", (p_cid,))
                cif_p = self._resolve_asset(c_rows[0]["cif_relpath"] if c_rows and c_rows[0]["cif_relpath"] else recipe.get("parent_cif"))
                conf_p = self._resolve_asset(c_rows[0]["pae_u8_relpath"] if c_rows and c_rows[0]["pae_u8_relpath"] else recipe.get("parent_confidence_npz"))
            elif recipe.get("parent_candidate_id") and recipe.get("parent_sequence"):
                p_cid = str(recipe["parent_candidate_id"])
                p_seq = str(recipe["parent_sequence"])
                p_ipsae = float(recipe["parent_ipsae_min"])
                cif_p = self._resolve_asset(recipe.get("parent_cif"))
                conf_p = self._resolve_asset(recipe.get("parent_confidence_npz"))
            else:
                picked_cdr = self._select_parent_candidate(
                    store,
                    target_id,
                    arm_id=str(arm["arm_id"]),
                    round_idx=round_idx,
                    recipe=recipe,
                    min_ipsae=min_ipsae,
                    max_ipsae=max_ipsae,
                    require_cif=True,
                    require_pae=True,
                )
                if picked_cdr is None:
                    return None
                c_row, p_ipsae, cif_p, conf_p = picked_cdr
                p_cid = str(c_row["candidate_id"])
                p_seq = str(c_row["sequence"])

            ok_elig, _ = is_eligible_for_local_cdr_evolve(
                p_ipsae,
                is_converged=bool(recipe.get("early_stop", False)),
                min_ipsae=min_ipsae,
                max_ipsae=max_ipsae,
            )
            if not ok_elig or cif_p is None or conf_p is None:
                return None

            pae, plddt, tokens, chains = _load_pae_plddt_and_tokens(
                cif_p, conf_p, tok_p, target_chains_hint=recipe.get("target_chains")
            )
            site_plan = select_editable_cdr_sites(
                cif_p, pae, plddt, tokens, chains, p_seq,
                molecule_type=str(target["molecule_type"]),
                n_sites=int(recipe.get("n_sites", 6)),
            )
            existing = {
                r["sequence"]
                for r in store.query_all("SELECT sequence FROM candidates WHERE target_id=?", (target_id,))
            }
            variants = generate_round_variants(
                p_seq,
                site_plan,
                n_targeted=int(recipe.get("n_targeted", 3)),
                n_explore=int(recipe.get("n_explore", 1)),
                seed=int(recipe.get("seed", 42)) + round_idx,
                existing_sequences=existing,
            )
            if not variants:
                return None

            from src.core.clustering import resolve_cluster_id

            cand_specs = []
            for v in variants:
                cid = f"{arm['arm_id']}-r{round_idx + 1}-{v['variant_id']}"
                ok_t0, reasons = run_t0_checks(
                    v["sequence"],
                    molecule_type=str(target["molecule_type"]),
                    len_min=int(target["len_min"]),
                    len_max=int(target["len_max"]),
                )
                v_cluster = resolve_cluster_id(
                    store,
                    target_id,
                    v["sequence"],
                    molecule_type=str(target["molecule_type"]),
                    parent_cid=p_cid,
                )
                store.record_candidate(
                    cid,
                    target_id=target_id,
                    arm_id=str(arm["arm_id"]),
                    parent_backbone_id=p_cid,
                    parent_cid=p_cid,
                    cluster_id=v_cluster,
                    sequence=v["sequence"],
                    generation_round=round_idx + 1,
                    t0_pass=ok_t0,
                    rejection_reasons=reasons,
                    retention_tier="AUDIT_ONLY",
                )
                if ok_t0:
                    cand_specs.append({
                        "candidate_id": cid,
                        "sequence": v["sequence"],
                        "parent_backbone_id": p_cid,
                        "parent_cid": p_cid,
                        "kind": v["kind"],
                        "mutations": v["mutations"],
                    })
            if not cand_specs:
                return None

            return {
                "kind": "ESMFOLD2_SCORE",
                "environment": "env_esmfold2_full",
                "requested_vram_gb": float(target["calibrated_vram_gb"] or 18.0),
                "n_preds": len(cand_specs),
                "evolution_round": round_idx + 1,
                "parent_records": [{"candidate_id": p_cid, "sequence": p_seq, "ipsae_min": p_ipsae}],
                "candidates": cand_specs,
                "seeds": [42],
                "targeted_sites": site_plan["targeted_sites"],
            }

        return None

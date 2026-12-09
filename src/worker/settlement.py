"""Pure-Python scientific job output extraction, T0 filtering, official scoring settlement, and ScienceJobCodec."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import gemmi
import numpy as np
import yaml

from src.core.store import FlywheelStore
from src.science.generators.rfd4 import extract_cif_sequence_masks
from src.science.scoring.metrics import interface_confidence
from src.worker.staging import (
    ScienceJobStagingMixin,
    _load_pae_plddt_and_tokens,
    parse_fasta_records,
    run_t0_checks,
)


class ScienceJobSettlementMixin:
    """Zero-SSH output parsing, T0 compliance gating, and downstream job handoff."""

    project_root: Path
    store: FlywheelStore
    envs: dict[str, Any]

    def _settle_extracted_outputs(
        self,
        job: dict[str, Any],
        execution: dict[str, Any],
        extract_dir: Path,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]] | dict[str, Any]:
        job_id = str(job["job_id"])
        kind = str(payload.get("kind") or "")
        meta = payload.get("stage_meta") or {}

        if kind in {"RFD4_PARTIAL_GEN", "RFD4_DENOVO_GEN"}:
            vhh_design = meta.get("vhh_design")
            target_rfd4_chains = set(meta.get("target_rfd4_chains") or [])
            if not target_rfd4_chains and meta.get("rfd4_target_map"):
                target_rfd4_chains = {str(r["rfd4_chain"]) for r in meta["rfd4_target_map"]}
            handoff_dir = self.project_root / "runs/_flywheel/scratch" / f"handoff_{job_id}"
            handoff_dir.mkdir(parents=True, exist_ok=True)
            cifs = sorted((extract_dir / "output").glob("backbone_*.cif"))
            backbones = []
            for idx, cif_p in enumerate(cifs):
                st = gemmi.read_structure(str(cif_p))
                if meta.get("binder_chain"):
                    b_chain_name = str(meta["binder_chain"])
                else:
                    non_t = [
                        ch.name
                        for ch in st[0]
                        if ch.name not in target_rfd4_chains
                        and any(r.het_flag == "A" and r.find_atom("CA", "*") is not None for r in ch)
                    ]
                    if len(non_t) != 1:
                        continue
                    b_chain_name = non_t[0]
                b_ch = st[0].find_chain(b_chain_name)
                if b_ch is None:
                    continue
                res = [r for r in b_ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
                if not res:
                    continue
                bseq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in res)

                if vhh_design:
                    fw_pos = vhh_design.get("framework_positions")
                    des_pos = vhh_design.get("design_positions")
                    if fw_pos is None or des_pos is None:
                        cif_masks = extract_cif_sequence_masks(cif_p, b_chain_name)
                        if cif_masks is None:
                            continue
                        des_pos, fw_pos = cif_masks
                    fw_actual = "".join(bseq[p - 1] for p in fw_pos if p <= len(bseq))
                    if fw_actual != vhh_design["expected_framework_seq"]:
                        continue
                    eff_design_pos = [int(p) for p in des_pos]
                    eff_fw_pos = [int(p) for p in fw_pos]
                else:
                    raw_des = meta.get("design_positions")
                    eff_design_pos = [int(p) for p in raw_des] if raw_des else list(range(1, len(res) + 1))
                    eff_fw_pos = []

                pdb_out = handoff_dir / f"rfd4_{job_id}_{idx:02d}.pdb"
                st.write_pdb(str(pdb_out))
                backbones.append({
                    "backbone_id": f"{job_id}-b{idx:02d}",
                    "pdb_path": str(pdb_out),
                    "binder_chain": b_chain_name,
                    "design_positions": eff_design_pos,
                    "framework_positions": eff_fw_pos,
                    "expected_framework_seq": vhh_design["expected_framework_seq"] if vhh_design else None,
                })
            if not backbones:
                shutil.rmtree(handoff_dir, ignore_errors=True)
                return {
                    "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                    "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                    "summary": {"produced": 0, "empty_reason": "ZERO_VALID_BACKBONES"},
                    "empty_reason": "ZERO_VALID_BACKBONES",
                    "next_jobs": [],
                }
            mpnn_job = {
                "kind": "PROTEINMPNN_DESIGN",
                "environment": "env_proteinmpnn",
                "requested_vram_gb": 1.5,
                "n_preds": len(backbones) * int(payload.get("mpnn_count", 4)),
                "backbones": backbones,
                "mpnn_count": int(payload.get("mpnn_count", 4)),
                "temperature": float(payload.get("temperature", 0.15)),
                "seed": int(payload.get("seed", 42)),
                "molecule_type": payload.get("molecule_type", "VHH"),
                "handoff_dir": str(handoff_dir),
                "max_esmfold_candidates": int(payload.get("max_esmfold_candidates", 6)),
            }
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {"produced": len(backbones)},
                "next_jobs": [mpnn_job],
            }

        if kind == "BINDCRAFT2_GEN":
            from src.core.clustering import resolve_cluster_id
            from src.science.generators.artifacts import _import_bindcraft2_backbone

            t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (job["target_id"],))[0]
            mtype = str(t_row["molecule_type"])
            exec_spec = dict(execution.get("spec") or {})
            if "bindcraft2_target_map" not in exec_spec and meta.get("bindcraft2_target_map"):
                exec_spec["bindcraft2_target_map"] = meta["bindcraft2_target_map"]
            exec_spec.setdefault("molecule_type", mtype)
            exec_stub = {**execution, "spec": exec_spec}

            cifs = sorted((extract_dir / "output").glob("backbone_*.cif"))
            own_cids = {f"{job_id}-bc{idx:02d}" for idx in range(len(cifs) + 4)}
            seen_seqs = {
                r["sequence"]
                for r in self.store.query_all(
                    "SELECT candidate_id, sequence FROM candidates WHERE target_id=?", (job["target_id"],)
                )
                if str(r["candidate_id"]) not in own_cids
            }
            handoff_dir = self.project_root / "runs/_flywheel/scratch" / f"handoff_{job_id}"
            handoff_dir.mkdir(parents=True, exist_ok=True)
            passing: list[dict[str, Any]] = []
            mpnn_backbones: list[dict[str, Any]] = []
            for idx, cif_p in enumerate(cifs):
                try:
                    st = gemmi.read_structure(str(cif_p))
                    model = st[0]
                    res_order = [
                        (ch.name, r)
                        for ch in model
                        for r in ch
                        if r.het_flag == "A" and r.find_atom("CA", "*") is not None
                    ]
                    _, generated_set, b_chain_name, codesigned_seq = _import_bindcraft2_backbone(
                        cif_p, exec_stub, model, res_order, {"molecule_type": mtype}
                    )
                except Exception:
                    continue
                b_ch = model.find_chain(b_chain_name)
                if b_ch is None:
                    continue
                b_res = [r for r in b_ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
                if not b_res:
                    continue
                seq = str(codesigned_seq or "").strip().upper()
                bb_id = f"{job_id}-b{idx:02d}"
                cid = f"{job_id}-bc{idx:02d}"
                ok, reasons = run_t0_checks(
                    seq,
                    molecule_type=mtype,
                    len_min=int(t_row["len_min"]),
                    len_max=int(t_row["len_max"]),
                )
                if seq in seen_seqs:
                    ok = False
                    if "DUPLICATE_SEQUENCE" not in reasons:
                        reasons.append("DUPLICATE_SEQUENCE")
                cluster_id = resolve_cluster_id(self.store, str(job["target_id"]), seq, molecule_type=mtype)
                if ok:
                    seen_seqs.add(seq)
                    passing.append({
                        "candidate_id": cid,
                        "sequence": seq,
                        "parent_backbone_id": bb_id,
                        "cluster_id": cluster_id,
                    })
                self.store.record_candidate(
                    cid,
                    target_id=str(job["target_id"]),
                    arm_id=str(job["arm_id"]),
                    parent_backbone_id=bb_id,
                    cluster_id=cluster_id,
                    sequence=seq,
                    t0_pass=ok,
                    rejection_reasons=reasons,
                    retention_tier="AUDIT_ONLY",
                )
                # Also export backbone PDB for companion ProteinMPNN diversification
                des_pos = [
                    i1
                    for i1, r in enumerate(b_res, 1)
                    if (b_chain_name, r.seqid.num, r.seqid.icode) in generated_set
                ] or list(range(1, len(b_res) + 1))
                fw_pos = [i1 for i1 in range(1, len(b_res) + 1) if i1 not in set(des_pos)]
                exp_fw = "".join(seq[p - 1] for p in fw_pos if p <= len(seq)) if (mtype.upper() == "VHH" and fw_pos) else None
                pdb_out = handoff_dir / f"bc2_{job_id}_{idx:02d}.pdb"
                st.write_pdb(str(pdb_out))
                mpnn_backbones.append({
                    "backbone_id": bb_id,
                    "pdb_path": str(pdb_out),
                    "binder_chain": b_chain_name,
                    "design_positions": des_pos,
                    "framework_positions": fw_pos if exp_fw else [],
                    "expected_framework_seq": exp_fw,
                })

            next_jobs: list[dict[str, Any]] = []
            cap = int(payload.get("max_esmfold_candidates", 8))
            selected = passing[:cap]
            if selected:
                next_jobs.append({
                    "kind": "ESMFOLD2_SCORE",
                    "environment": "env_esmfold2_full",
                    "requested_vram_gb": float(t_row["calibrated_vram_gb"] or 18.0),
                    "n_preds": len(selected),
                    "candidates": selected,
                    "seeds": [42],
                })
            run_mpnn = bool(payload.get("also_mpnn", True)) or not selected
            if mpnn_backbones and run_mpnn:
                mpnn_cnt = int(payload.get("mpnn_count", 4))
                next_jobs.append({
                    "kind": "PROTEINMPNN_DESIGN",
                    "environment": "env_proteinmpnn",
                    "requested_vram_gb": 1.5,
                    "n_preds": len(mpnn_backbones) * mpnn_cnt,
                    "backbones": mpnn_backbones,
                    "mpnn_count": mpnn_cnt,
                    "temperature": float(payload.get("temperature", 0.15)),
                    "seed": int(payload.get("seed", 42)),
                    "molecule_type": mtype,
                    "handoff_dir": str(handoff_dir),
                    "max_esmfold_candidates": max(2, cap),
                })
            else:
                shutil.rmtree(handoff_dir, ignore_errors=True)
            empty_reason = None if next_jobs else "ZERO_VALID_BINDCRAFT2_DESIGNS"
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {"produced": len(cifs), "codesigned_passing": len(selected), "mpnn_backbones": len(mpnn_backbones)},
                "empty_reason": empty_reason,
                "next_jobs": next_jobs,
            }

        if kind == "PPIFLOW_GEN":
            from src.science.generators.artifacts import _import_ppiflow_backbone

            t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (job["target_id"],))[0]
            mtype = str(t_row["molecule_type"])
            exec_spec = dict(execution.get("spec") or {})
            for k in ("mode", "ppiflow_target_map", "ppiflow_target_chain", "fixed_binder_positions"):
                if k not in exec_spec and meta.get(k) is not None:
                    exec_spec[k] = meta[k]
            exec_stub = {**execution, "spec": exec_spec}

            handoff_dir = self.project_root / "runs/_flywheel/scratch" / f"handoff_{job_id}"
            handoff_dir.mkdir(parents=True, exist_ok=True)
            pdbs = sorted((extract_dir / "output").glob("backbone_*.pdb"))
            backbones = []
            for idx, pdb_p in enumerate(pdbs):
                try:
                    st = gemmi.read_structure(str(pdb_p))
                    model = st[0]
                    res_order = [
                        (ch.name, r)
                        for ch in model
                        for r in ch
                        if r.het_flag == "A" and r.find_atom("CA", "*") is not None
                    ]
                    _, generated_set, b_chain_name, _ = _import_ppiflow_backbone(pdb_p, exec_stub, model, res_order)
                except Exception:
                    continue
                b_ch = model.find_chain(b_chain_name)
                if b_ch is None:
                    continue
                b_res = [r for r in b_ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
                if not b_res:
                    continue
                bseq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in b_res)
                des_pos = [
                    i1
                    for i1, r in enumerate(b_res, 1)
                    if (b_chain_name, r.seqid.num, r.seqid.icode) in generated_set
                ] or list(range(1, len(b_res) + 1))
                fw_pos = [i1 for i1 in range(1, len(b_res) + 1) if i1 not in set(des_pos)]
                exp_fw = "".join(bseq[p - 1] for p in fw_pos if p <= len(bseq)) if (mtype.upper() == "VHH" and fw_pos) else None
                pdb_out = handoff_dir / f"ppiflow_{job_id}_{idx:02d}.pdb"
                st.write_pdb(str(pdb_out))
                backbones.append({
                    "backbone_id": f"{job_id}-b{idx:02d}",
                    "pdb_path": str(pdb_out),
                    "binder_chain": b_chain_name,
                    "design_positions": des_pos,
                    "framework_positions": fw_pos if exp_fw else [],
                    "expected_framework_seq": exp_fw,
                })
            if not backbones:
                shutil.rmtree(handoff_dir, ignore_errors=True)
                return {
                    "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                    "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                    "summary": {"produced": 0, "empty_reason": "ZERO_VALID_BACKBONES"},
                    "empty_reason": "ZERO_VALID_BACKBONES",
                    "next_jobs": [],
                }
            mpnn_cnt = int(payload.get("mpnn_count", 6))
            mpnn_job = {
                "kind": "PROTEINMPNN_DESIGN",
                "environment": "env_proteinmpnn",
                "requested_vram_gb": 1.5,
                "n_preds": len(backbones) * mpnn_cnt,
                "backbones": backbones,
                "mpnn_count": mpnn_cnt,
                "temperature": float(payload.get("temperature", 0.15)),
                "seed": int(payload.get("seed", 42)),
                "molecule_type": mtype,
                "handoff_dir": str(handoff_dir),
                "max_esmfold_candidates": int(payload.get("max_esmfold_candidates", 6)),
            }
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {"produced": len(backbones)},
                "next_jobs": [mpnn_job],
            }

        if kind == "PROTEINMPNN_DESIGN":
            from src.core.clustering import resolve_cluster_id

            t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (job["target_id"],))[0]
            mtype = str(t_row["molecule_type"])
            # Exclude rows belonging to this exact job's backbones so settlement replay never self-duplicates
            own_cids = {
                f"{bb['backbone_id']}-s{idx:02d}"
                for bb in payload["backbones"]
                for idx in range(1, int(payload.get("mpnn_count", 16)) + 5)
            }
            seen_seqs = {
                r["sequence"]
                for r in self.store.query_all(
                    "SELECT candidate_id, sequence FROM candidates WHERE target_id=?", (job["target_id"],)
                )
                if str(r["candidate_id"]) not in own_cids
            }
            passing: list[dict[str, Any]] = []
            n_total = 0
            n_dup = 0
            reason_counts: dict[str, int] = {}
            for bb in payload["backbones"]:
                fa_path = extract_dir / "output/seqs" / f"{Path(bb['pdb_path']).stem}.fa"
                if not fa_path.is_file():
                    continue
                recs = parse_fasta_records(fa_path.read_text(encoding="utf-8"))
                for sidx, (hdr, seq) in enumerate(recs[1:], 1):
                    n_total += 1
                    seq = seq.strip().upper()
                    cid = f"{bb['backbone_id']}-s{sidx:02d}"
                    ok, reasons = run_t0_checks(
                        seq,
                        molecule_type=mtype,
                        len_min=int(t_row["len_min"]),
                        len_max=int(t_row["len_max"]),
                        expected_fw_positions=bb.get("framework_positions"),
                        expected_fw_seq=bb.get("expected_framework_seq"),
                    )
                    if seq in seen_seqs:
                        n_dup += 1
                        if ok:
                            ok = False
                        if "DUPLICATE_SEQUENCE" not in reasons:
                            reasons.append("DUPLICATE_SEQUENCE")
                    for rsn in reasons:
                        reason_counts[rsn] = reason_counts.get(rsn, 0) + 1
                    cluster_id = resolve_cluster_id(
                        self.store,
                        str(job["target_id"]),
                        seq,
                        molecule_type=mtype,
                    )
                    if ok:
                        seen_seqs.add(seq)
                        passing.append({
                            "candidate_id": cid,
                            "sequence": seq,
                            "parent_backbone_id": bb["backbone_id"],
                            "cluster_id": cluster_id,
                        })
                    self.store.record_candidate(
                        cid,
                        target_id=str(job["target_id"]),
                        arm_id=str(job["arm_id"]),
                        parent_backbone_id=str(bb["backbone_id"]),
                        cluster_id=cluster_id,
                        sequence=seq,
                        t0_pass=ok,
                        rejection_reasons=reasons,
                        retention_tier="AUDIT_ONLY",
                    )
            if payload.get("handoff_dir"):
                shutil.rmtree(Path(payload["handoff_dir"]), ignore_errors=True)
            cap = int(payload.get("max_esmfold_candidates", 6))
            selected = passing[:cap]
            next_jobs = []
            if selected:
                next_jobs.append({
                    "kind": "ESMFOLD2_SCORE",
                    "environment": "env_esmfold2_full",
                    "requested_vram_gb": float(t_row["calibrated_vram_gb"] or 18.0),
                    "n_preds": len(selected),
                    "candidates": selected,
                    "seeds": [42],
                })
            empty_reason = None
            if not selected:
                if n_total == 0:
                    empty_reason = "MISSING_MPNN_FASTA"
                elif reason_counts:
                    top_rsn = max(reason_counts.items(), key=lambda kv: kv[1])[0]
                    empty_reason = f"ALL_T0_REJECTED:{top_rsn}"
                else:
                    empty_reason = "ZERO_SELECTED_CANDIDATES"
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {
                    "produced": n_total,
                    "t0_pass": len(passing),
                    "duplicate_count": n_dup,
                    "scheduled_score": len(selected),
                    **({"empty_reason": empty_reason} if empty_reason else {}),
                },
                **({"empty_reason": empty_reason} if empty_reason else {}),
                "next_jobs": next_jobs,
            }

        # Scoring jobs (ESMFOLD2_SCORE / STABILITY_5SEED)
        return self._score_extracted_esmfold2(job, extract_dir, payload)

    def _score_extracted_esmfold2(
        self,
        job: dict[str, Any],
        extract_dir: Path,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        meta = payload.get("stage_meta") or {}
        kind = str(payload.get("kind") or "")
        manifest_preds = json.loads((extract_dir / "output/predictions.json").read_text(encoding="utf-8"))
        pred_meta = meta.get("pred_meta") or {}
        spec_by_pid: dict[str, dict[str, Any]] | None = None
        scored_records: list[dict[str, Any]] = []
        for p in manifest_preds:
            pid = str(p["prediction_id"])
            pm = pred_meta.get(pid)
            if pm is None:
                if spec_by_pid is None:
                    spec_by_pid = {}
                    payload_cands = {
                        str(item["candidate_id"]): item
                        for item in (payload.get("candidates") or ())
                        if isinstance(item, dict) and item.get("candidate_id")
                    }
                    spec_path = extract_dir / "scoring_spec.json"
                    if spec_path.is_file():
                        try:
                            spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
                            for sp in (spec_doc.get("predictions") or ()):
                                sp_id = str(sp.get("prediction_id") or "")
                                if not sp_id:
                                    continue
                                sp_cid = str(sp["candidate_id"])
                                sp_chains = sp.get("chains") or []
                                binder_seq = next(
                                    (str(c.get("sequence") or "") for c in sp_chains if c.get("role") == "binder"),
                                    "",
                                )
                                proto = sp.get("protocol") or {}
                                raw_seed = proto.get("seed")
                                seed_val = int(raw_seed) if (raw_seed is not None and raw_seed != "") else 42
                                c_item = payload_cands.get(sp_cid)
                                p_bb = c_item.get("parent_backbone_id") if c_item is not None else None
                                has_p_cid = bool(c_item is not None and "parent_cid" in c_item)
                                p_cid = c_item.get("parent_cid") if has_p_cid else None
                                if (p_bb is None or not has_p_cid) and getattr(self, "store", None) is not None:
                                    db_rows = self.store.query_all(
                                        "SELECT parent_backbone_id, parent_cid FROM candidates WHERE candidate_id=?",
                                        (sp_cid,),
                                    )
                                    if db_rows:
                                        if p_bb is None and db_rows[0].get("parent_backbone_id"):
                                            p_bb = db_rows[0]["parent_backbone_id"]
                                        if not has_p_cid:
                                            p_cid = db_rows[0].get("parent_cid")
                                            has_p_cid = True
                                p_bb_str = str(p_bb or sp.get("parent_backbone_id") or sp_cid)
                                if not has_p_cid and p_cid is None and "parent_cid" in sp:
                                    p_cid = sp.get("parent_cid")
                                spec_by_pid[sp_id] = {
                                    "candidate_id": sp_cid,
                                    "parent_backbone_id": p_bb_str,
                                    "parent_cid": p_cid,
                                    "sequence": binder_seq,
                                    "seed": seed_val,
                                    "protocol_digest": str(proto.get("cache_key") or ""),
                                    "chains": sp_chains,
                                }
                        except Exception:
                            pass
                pm = spec_by_pid[pid]
            struct_p = extract_dir / p["structure_path"]
            pae_p = extract_dir / p["pae_path"]
            tok_p = extract_dir / p["chain_token_map"]
            with np.load(pae_p, allow_pickle=False) as d:
                pae = np.asarray(d["pae"], dtype=np.float32)
                plddt_vec = np.asarray(d["plddt"], dtype=np.float32)
            tokens = json.loads(tok_p.read_text(encoding="utf-8"))
            ic = interface_confidence(pae, tokens, pm["chains"], 10.0)
            b_idx = [t["token_index"] for t in tokens if t["chain_id"] in {c["id"] for c in pm["chains"] if c["role"] == "binder"}]
            scored_records.append({
                "candidate_id": pm["candidate_id"],
                "prediction_id": pid,
                "arm_id": job["arm_id"],
                "parent_backbone_id": pm["parent_backbone_id"],
                "parent_cid": pm.get("parent_cid"),
                "sequence": pm["sequence"],
                "protocol_digest": pm["protocol_digest"],
                "seed": int(pm["seed"]),
                "tier": p.get("tier") or ("T2_STABILITY" if kind == "STABILITY_5SEED" else "T2"),
                "ipsae_min": float(ic["ipsae_min"]),
                "plddt_binder": float(plddt_vec[b_idx].mean()),
                "plddt_complex": float(plddt_vec.mean()),
                "peak_vram_mb": float(p.get("peak_vram_mb") or 0.0),
                "inference_sec": float(p.get("inference_sec") or 0.0),
                "structure_path": str(struct_p),
                "confidence_path": str(pae_p),
                "pae": pae,
                "plddt_vec": plddt_vec,
                "tokens": tokens,
                "input_chains": pm["chains"],
                "t0_pass": True,
            })
        return scored_records


class ScienceJobCodec(ScienceJobStagingMixin, ScienceJobSettlementMixin):
    """Standalone zero-SSH scientific staging and output settlement codec for compute-hub providers."""

    def __init__(
        self,
        project_root: Path,
        store: FlywheelStore,
        *,
        executors_cfg_path: Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.store = store
        self.executors_cfg_path = executors_cfg_path or (self.project_root / "configs/local/executors.yaml")
        if self.executors_cfg_path.is_file():
            self.executors_cfg = yaml.safe_load(self.executors_cfg_path.read_text(encoding="utf-8")) or {}
            self.envs = self.executors_cfg.get("environments") or {}
        else:
            self.executors_cfg = {}
            self.envs = {}

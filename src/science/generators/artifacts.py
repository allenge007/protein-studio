"""Import actual generator outputs with stable identities and explicit design masks."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import re
import tarfile
import uuid

import gemmi
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.core.utils import atomic_json
from src.science.target.context import dossier_directory
from src.science.target.epitope_contacts import chain_atom_scope
from src.science.target.msa import fasta_records

DECLARED_LENGTH_NOT_REALISED = "DECLARED_LENGTH_NOT_REALISED"


def contig_binder_length(contig):
    """Return the symmetric binder segment length encoded in a recorded contig."""
    if not isinstance(contig, str) or not contig.strip():
        return None
    segment = contig.replace(",", " ").split()[-1].split("/")[-1]
    start, _, end = segment.partition("-")
    if not start.isdigit() or start != end:
        return None
    return int(start)


def prepared_declared_length(run, backbone, manifest):
    """Read the declared binder length for this epitope from the S1 preparation."""
    try:
        dossier = dossier_directory(run, backbone.get("strategy_version", 1), manifest=manifest)
        path = dossier / "epitopes.yaml"
        if not path.is_file():
            return None, None
        entries = yaml.safe_load(path.read_text()).get("epitopes") or []
        entry = next((item for item in entries
                      if item.get("epitope_id") == backbone.get("epitope_id")), None)
        if entry and entry.get("declared_binder_length") is not None:
            return (entry["declared_binder_length"],
                    f"epitopes.yaml:{backbone.get('epitope_id')}.declared_binder_length")
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        return None, None
    return None, None


def resolve_length_contract(run, backbone, manifest):
    """Resolve DECLARED/EFFECTIVE length for a backbone, including legacy batches.

    New S2 imports carry ``binder_length_contract`` in the backbone record.  A batch
    imported before that field existed still records its S2 execution spec, so the
    effective length is recovered from the dispatched contig and the declared length
    from the preparation.  No value is inferred from the realised sequence.
    """
    recorded = backbone.get("binder_length_contract")
    spec = {}
    execution = backbone.get("execution")
    if execution:
        try:
            spec = (json.loads((run / execution).read_text()).get("spec") or {})
        except (OSError, ValueError, KeyError, TypeError):
            spec = {}
    if not isinstance(recorded, dict) or recorded.get("declared") is None:
        recorded = spec.get("binder_length_contract")
    if isinstance(recorded, dict) and recorded.get("declared") is not None:
        declared = recorded.get("declared")
        if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
            raise ValueError("Recorded declared_binder_length is not a positive integer")
        return {"declared": declared, "effective": recorded.get("effective"),
                "source": recorded.get("source"), "fallback_used": bool(recorded.get("fallback_used"))}
    declared, source = prepared_declared_length(run, backbone, manifest)
    effective = contig_binder_length(spec.get("contig"))
    return {"declared": declared, "effective": effective, "source": source,
            "fallback_used": declared is None and effective is not None}


def length_status(declared, effective, realised):
    if declared is None:
        return "NO_DECLARED_LENGTH"
    if realised == declared and (effective is None or effective == declared):
        return "REALISED"
    return DECLARED_LENGTH_NOT_REALISED


def unpack(archive_path, destination):
    destination = destination.resolve()
    extracted = []
    with tarfile.open(archive_path) as archive:
        for member in archive:
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination) or not member.isfile():
                raise ValueError("Scientific output archive must contain ordinary relative files")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
            extracted.append(target)
    return extracted


def mask_summary(mask):
    """Declared pin of one recorded RFdiffusion design mask (1-D boolean per residue)."""
    if mask is None:
        return None
    values = np.asarray(mask)
    return {"length": int(values.size),
            "true_count": int(np.count_nonzero(values)),
            "digest": hashlib.sha256(values.tobytes()).hexdigest()}


def emitted_input_record(execution, trb):
    """Record the generator input that produced an emitted design frame.

    The emitted S2 design frame carries only N,CA,C,O per residue, so a downstream
    census must know which target atom set the reported minima used.  This record
    pins the frozen full-atom prepared target (sha256), the contig naming every
    protomer, the hotspot set, the seed and the design mask of the recorded
    RFdiffusion TRB.
    """
    spec = execution.get("spec") or {}
    prepared = spec.get("target_preparation") or {}
    record = {"contract": "emitted_generator_input_v1",
              "generator": execution.get("adapter"),
              "prepared_target_sha256": prepared.get("prepared_sha256"),
              "prepared_target_source_sha256": prepared.get("source_sha256"),
              "prepared_target_path": prepared.get("prepared_path"),
              "prepared_target_source_path": prepared.get("source_path"),
              "contig": spec.get("contig"),
              "hotspots": spec.get("hotspots"),
              "seed": spec.get("seed"),
              "source": "execution.json spec"}
    if trb is not None:
        config = trb.get("config") or {}
        inference = config.get("inference") or {}
        contigmap = config.get("contigmap") or {}
        ppi = config.get("ppi") or {}
        record["mask"] = {"contract": "generator_design_mask_v1",
                          "mask_1d": mask_summary(trb.get("mask_1d")),
                          "sampled_mask": mask_summary(trb.get("sampled_mask")),
                          "contigs": list(contigmap.get("contigs") or []),
                          "ppi_hotspot_res": list(ppi.get("hotspot_res") or []),
                          "design_startnum": inference.get("design_startnum"),
                          "source": "recorded backbone TRB"}
        record["source"] += " + backbone TRB"
    return record


def emitted_scopes(structure, model, binder_chain):
    """Declare the atom set the emitted design frame actually carries, per chain."""
    target = {chain.name: chain_atom_scope(chain)
              for chain in model if chain.name != binder_chain}
    binder = next((chain_atom_scope(chain) for chain in model
                   if chain.name == binder_chain), None)
    return {"contract": "emitted_design_frame_atom_scope_v1",
            "target_copies": target, "binder": binder}


def _import_rfd4_backbone(pdb, execution, model, residue_order):
    """Validate and map RFD4-Proteina CIF chains, framework residues, and co-designed sequence."""
    from .rfd4 import extract_cif_sequence_masks

    spec = execution.get("spec") or {}
    target_map_spec = spec.get("rfd4_target_map") or []
    if not target_map_spec:
        raise ValueError("RFD4-Proteina execution spec is missing rfd4_target_map")
    by_target_chain = {}
    for entry in target_map_spec:
        by_target_chain.setdefault(str(entry["rfd4_chain"]), []).append(entry)

    target_mapping = {}
    for rfd4_chain, expected_rows in by_target_chain.items():
        chain_obj = next((ch for ch in model if ch.name == rfd4_chain), None)
        if chain_obj is None:
            raise ValueError(f"RFD4 output is missing target chain {rfd4_chain!r}")
        out_res = [r for r in chain_obj if r.het_flag == "A" and any(a.name == "CA" for a in r)]
        if len(out_res) != len(expected_rows):
            raise ValueError(f"RFD4 target chain {rfd4_chain!r} length changed ({len(out_res)} != {len(expected_rows)})")
        for exp, out_r in zip(expected_rows, out_res, strict=True):
            if exp.get("res_name") and out_r.name != exp["res_name"]:
                raise ValueError(f"RFD4 target sequence differs on {rfd4_chain}: {out_r.name} != {exp['res_name']}")
            target_mapping[(rfd4_chain, int(out_r.seqid.num))] = (str(exp["source_chain"]), int(exp["source_res_id"]))

    non_target = [ch.name for ch in model if ch.name not in by_target_chain]
    if len(non_target) != 1:
        raise ValueError(f"RFD4 generation must produce exactly one designed binder chain, got {non_target!r}")
    binder_chain = non_target[0]
    binder_res = [(ch, res) for ch, res in residue_order if ch == binder_chain]
    codesigned_sequence = "".join(gemmi.find_tabulated_residue(res.name).one_letter_code for _, res in binder_res)

    vhh_design = spec.get("vhh_design")
    if vhh_design:
        if binder_chain != vhh_design["framework_chain"]:
            raise ValueError(f"RFD4 VHH binder chain mismatch: expected {vhh_design['framework_chain']!r}, got {binder_chain!r}")
        cif_masks = extract_cif_sequence_masks(pdb, binder_chain)
        if vhh_design.get("design_positions") is not None:
            expected_design = list(vhh_design["design_positions"])
            if cif_masks is not None and not vhh_design.get("partial_mode") and cif_masks[0] != expected_design:
                raise ValueError("RFD4 VHH CIF sequence conditioning mask does not match requested CDR positions")
            design_idxs = set(expected_design)
        elif cif_masks is not None:
            design_idxs = set(cif_masks[0])
        else:
            raise ValueError("RFD4 VHH output missing deterministic or CIF sequence mask for variable CDRs")
        actual_fw = "".join(aa for idx1, aa in enumerate(codesigned_sequence, 1) if idx1 not in design_idxs)
        if actual_fw != vhh_design["expected_framework_seq"]:
            raise ValueError("RFD4 VHH output modified conserved framework residues")
        generated = {(binder_chain, res.seqid.num, res.seqid.icode)
                     for idx1, (_, res) in enumerate(binder_res, 1) if idx1 in design_idxs}
    else:
        generated = {(ch, res.seqid.num, res.seqid.icode) for ch, res in binder_res}
    return target_mapping, generated, binder_chain, codesigned_sequence


def _import_ppiflow_backbone(pdb, execution, model, residue_order):
    spec = execution.get("spec") or {}
    raw_map = list(spec.get("ppiflow_target_map") or [])
    if not raw_map:
        raise ValueError("PPIFlow execution is missing ppiflow_target_map")
    target_seq_expected = "".join(str(item["aa"]) for item in raw_map)

    chain_residues = {}
    chain_seqs = {}
    for chain in model:
        res = [r for r in chain if r.het_flag == "A" and any(a.name == "CA" for a in r)]
        if res:
            chain_residues[chain.name] = res
            chain_seqs[chain.name] = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in res
            )

    def _matches_target(seq):
        return len(seq) == len(target_seq_expected) and all(
            a == b or a == "X" for a, b in zip(seq, target_seq_expected)
        )

    candidates = [cid for cid, seq in chain_seqs.items() if seq == target_seq_expected]
    if not candidates:
        candidates = [cid for cid, seq in chain_seqs.items() if _matches_target(seq)]
    if not candidates:
        raise ValueError("PPIFlow output target chain does not match prepared target sequence")
    mode = str(spec.get("mode", "")).lower()
    if len(candidates) == 1:
        target_chain = candidates[0]
    else:
        preferred = "B" if mode in {"binder", "binder_partial"} else str(spec.get("ppiflow_target_chain", "A"))
        target_chain = preferred if preferred in candidates else candidates[-1]

    target_mapping = {}
    for res, entry in zip(chain_residues[target_chain], raw_map, strict=True):
        target_mapping[(target_chain, int(res.seqid.num))] = (
            str(entry["source_chain"]),
            int(entry["source_resnum"]),
        )

    other_chains = [cid for cid in chain_residues if cid != target_chain]
    if len(other_chains) != 1:
        raise ValueError(f"PPIFlow generation must produce one binder chain alongside target; got {other_chains}")
    binder_chain = other_chains[0]
    binder_res = chain_residues[binder_chain]
    fixed_pos_set = {int(p) for p in (spec.get("fixed_binder_positions") or [])}

    if mode == "nanobody":
        generated = set()
        for res in binder_res:
            ca = res.find_atom("CA", "*")
            if ca is not None and abs(float(ca.b_iso) - 2.0) < 0.1:
                generated.add((binder_chain, res.seqid.num, res.seqid.icode))
        if not generated:
            raise ValueError("PPIFlow nanobody output has no CDR B-factor (2.0) annotations")
    elif mode == "nanobody_partial":
        if fixed_pos_set:
            generated = {
                (binder_chain, res.seqid.num, res.seqid.icode)
                for idx1, res in enumerate(binder_res, 1)
                if idx1 not in fixed_pos_set
            }
        else:
            generated = {
                (binder_chain, res.seqid.num, res.seqid.icode)
                for res in binder_res
                if (ca := res.find_atom("CA", "*")) is not None and abs(float(ca.b_iso) - 4.0) >= 0.1
            }
        if not generated:
            raise ValueError("PPIFlow partial nanobody output has no designable CDR positions")
    elif mode == "binder_partial":
        generated = {
            (binder_chain, res.seqid.num, res.seqid.icode)
            for idx1, res in enumerate(binder_res, 1)
            if idx1 not in fixed_pos_set
        }
        if not generated:
            raise ValueError("PPIFlow partial binder output has no designable positions")
    else:
        generated = {(binder_chain, res.seqid.num, res.seqid.icode) for res in binder_res}
    return target_mapping, generated, binder_chain, None


def _import_bindcraft2_backbone(pdb, execution, model, residue_order, manifest):
    """Validate and map BindCraft2 CIF chains, VHH framework/CDRs, and co-designed sequence."""
    from .bindcraft2 import identify_vhh_cdr_and_framework

    spec = execution.get("spec") or {}
    raw_map = list(spec.get("bindcraft2_target_map") or [])
    if not raw_map:
        raise ValueError("BindCraft2 execution is missing bindcraft2_target_map")

    expected_by_src = {}
    for entry in raw_map:
        expected_by_src.setdefault(str(entry["source_chain"]), []).append(
            (int(entry["source_resnum"]), str(entry["aa"]))
        )

    chain_residues = {}
    chain_seqs = {}
    for chain in model:
        res = [r for r in chain if r.het_flag == "A" and any(a.name == "CA" for a in r)]
        if res:
            chain_residues[chain.name] = res
            chain_seqs[chain.name] = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in res
            )

    def _seq_matches(actual_seq, expected_seq):
        return len(actual_seq) == len(expected_seq) and all(
            a == b or a == "X" or b == "X" for a, b in zip(actual_seq, expected_seq)
        )

    matched_target_chains = set()
    target_mapping = {}
    for src_ch, exp_rows in expected_by_src.items():
        exp_seq = "".join(aa for _, aa in exp_rows)
        if src_ch in chain_seqs and src_ch not in matched_target_chains and _seq_matches(chain_seqs[src_ch], exp_seq):
            actual_ch = src_ch
        else:
            actual_ch = next(
                (cid for cid, seq in chain_seqs.items() if cid not in matched_target_chains and _seq_matches(seq, exp_seq)),
                None,
            )
        if actual_ch is None:
            raise ValueError(f"BindCraft2 output missing expected target chain {src_ch!r} in {pdb}")
        matched_target_chains.add(actual_ch)
        for res, (src_resnum, _) in zip(chain_residues[actual_ch], exp_rows, strict=True):
            target_mapping[(actual_ch, int(res.seqid.num))] = (src_ch, src_resnum)

    other_chains = [cid for cid in chain_residues if cid not in matched_target_chains]
    if len(other_chains) != 1:
        raise ValueError(f"BindCraft2 generation must produce one binder chain alongside target; got {other_chains!r}")
    binder_chain = other_chains[0]
    binder_res = chain_residues[binder_chain]
    codesigned_sequence = "".join(
        gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in binder_res
    )

    mol_type = str(spec.get("molecule_type") or manifest.get("molecule_type") or "").upper()
    if mol_type == "VHH":
        design_pos_1based, _ = identify_vhh_cdr_and_framework(codesigned_sequence)
        design_set = set(design_pos_1based)
        generated = {
            (binder_chain, res.seqid.num, res.seqid.icode)
            for idx1, res in enumerate(binder_res, 1)
            if idx1 in design_set
        }
    else:
        generated = {(binder_chain, res.seqid.num, res.seqid.icode) for res in binder_res}
    return target_mapping, generated, binder_chain, codesigned_sequence


def import_backbones(run, task_directory, collected, epitope_id, branch_id, strategy_version):
    manifest = json.loads((run / "manifest.json").read_text())
    execution = json.loads((collected / "execution.json").read_text())
    extracted = unpack(collected / "outputs.tar.gz", task_directory / "upstream")
    backbones = []
    suffix = ".cif" if execution["adapter"] in {"rfd4_proteina", "rfd4_proteina_partial", "bindcraft2"} else ".pdb"
    pdbs = sorted(path for path in extracted if path.parent == (task_directory / "upstream/output").resolve()
                  and path.match(f"backbone_*{suffix}"))
    for number, pdb in enumerate(pdbs, 1):
        structure = gemmi.read_structure(str(pdb))
        model = structure[0]
        residue_order = [(chain.name, residue) for chain in model for residue in chain if residue.het_flag == "A" and any(a.name == "CA" for a in residue)]
        target_mapping = {}
        codesigned_sequence = None
        if execution["adapter"] == "rfantibody":
            trb = None
            binder_chain = "H"
            generated = set()
            for line in pdb.read_text().splitlines():
                match = re.search(r"PDBinfo-LABEL:\s*(\d+)\s+(H[123])\b", line)
                if match:
                    chain, residue = residue_order[int(match[1]) - 1]
                    if chain != binder_chain:
                        raise ValueError("HLT CDR label points outside the heavy chain")
                    generated.add((chain, residue.seqid.num, residue.seqid.icode))
            if not generated:
                raise ValueError("RFantibody output has no explicit HLT CDR labels")
            source_target = gemmi.read_structure(str(run / execution["spec"]["target_pdb"]))
            original_target = [(c.name, r) for c in source_target[0] for r in c if r.het_flag == "A" and any(a.name == "CA" for a in r)]
            output_target = [(c, r) for c, r in residue_order if c == "T"]
            if len(original_target) != len(output_target):
                raise ValueError("RFantibody target length changed; explicit crop mapping is required")
            for (source_chain, source_residue), (out_chain, out_residue) in zip(original_target, output_target):
                if source_residue.name != out_residue.name:
                    raise ValueError("RFantibody target sequence/order differs from its recorded input")
                target_mapping[(out_chain, out_residue.seqid.num)] = (source_chain, source_residue.seqid.num)
        elif execution["adapter"] == "rfdiffusion":
            # This TRB was produced by our recorded upstream process, never accepted from arbitrary uploads.
            if pdb.with_suffix(".trb") not in extracted:
                raise ValueError("Current generator archive is missing its backbone TRB")
            with pdb.with_suffix(".trb").open("rb") as stream:
                trb = pickle.load(stream)
            # Current upstream preserves source chain IDs in PDB while TRB's contig
            # labels can differ. idx0 tracks the actual tensor/PDB residue order.
            for index, ref in zip(trb["complex_con_hal_idx0"], trb["complex_con_ref_pdb_idx"], strict=True):
                chain, residue = residue_order[int(index)]
                target_mapping[(chain, residue.seqid.num)] = (str(ref[0]), int(ref[1]))
            fixed = set(target_mapping)
            generated = {(chain, residue.seqid.num, residue.seqid.icode) for chain, residue in residue_order
                         if (chain, residue.seqid.num) not in fixed}
            chains = {item[0] for item in generated}
            if len(chains) != 1:
                raise ValueError("Minibinder generation must produce exactly one designed chain")
            binder_chain = chains.pop()
        elif execution["adapter"] in {"rfd4_proteina", "rfd4_proteina_partial"}:
            trb = None
            target_mapping, generated, binder_chain, codesigned_sequence = _import_rfd4_backbone(
                pdb, execution, model, residue_order
            )
        elif execution["adapter"] in {"ppiflow", "ppiflow_partial"}:
            trb = None
            target_mapping, generated, binder_chain, codesigned_sequence = _import_ppiflow_backbone(
                pdb, execution, model, residue_order
            )
        elif execution["adapter"] == "bindcraft2":
            trb = None
            target_mapping, generated, binder_chain, codesigned_sequence = _import_bindcraft2_backbone(
                pdb, execution, model, residue_order, manifest
            )
        else:
            raise ValueError("Output does not belong to a backbone generator")
        mapping, design_positions, framework = [], [], {}
        for chain in model:
            position = 0
            for residue in chain:
                if residue.het_flag != "A" or not any(a.name == "CA" for a in residue):
                    continue
                position += 1
                original = (chain.name, residue.seqid.num, residue.seqid.icode)
                aa = gemmi.find_tabulated_residue(residue.name).one_letter_code
                mapping.append({"chain": chain.name, "author_residue": residue.seqid.num,
                                "insertion_code": residue.seqid.icode.strip(), "mpnn_position": position, "amino_acid": aa})
                if (chain.name, residue.seqid.num) in target_mapping:
                    source_chain, source_position = target_mapping[(chain.name, residue.seqid.num)]
                    mapping[-1].update(target_tool_chain=source_chain, target_uniprot_position=source_position)
                if chain.name == binder_chain:
                    if original in generated:
                        design_positions.append(position)
                    else:
                        framework[str(position)] = aa
                residue.seqid = gemmi.SeqId(position, " ")
        identity = str(uuid.uuid5(uuid.UUID(manifest["run_uid"]), hashlib.sha256(pdb.read_bytes()).hexdigest()))
        display = f"{epitope_id}-b{number:02d}"
        mpnn_path = task_directory / "mpnn_inputs" / f"backbone_{identity}.pdb"
        mpnn_path.parent.mkdir(parents=True, exist_ok=True)
        structure.write_pdb(str(mpnn_path))
        backbone = {"parent_backbone_id": identity, "display_id": display, "branch_id": branch_id,
                    "epitope_id": epitope_id, "strategy_version": strategy_version, "generator": execution["adapter"],
                    "source_pdb": str(pdb.relative_to(run)), "mpnn_pdb": str(mpnn_path.relative_to(run)),
                    "binder_chain": binder_chain, "design_positions": design_positions,
                    "fixed_framework": framework, "chain_map": mapping, "execution": str((collected / "execution.json").relative_to(run)),
                    "emitted_atom_scope": emitted_scopes(structure, model, binder_chain),
                    "emitted_input": emitted_input_record(execution, trb)}
        if codesigned_sequence is not None:
            backbone["codesigned_sequence"] = codesigned_sequence
        fw_spec = (execution.get("spec") or {}).get("framework_pdb")
        if fw_spec:
            backbone["framework_name"] = Path(fw_spec).name
        contract = (execution.get("spec") or {}).get("binder_length_contract")
        if execution["adapter"] in {"rfdiffusion", "rfd4_proteina", "rfd4_proteina_partial", "ppiflow", "ppiflow_partial", "bindcraft2"} and isinstance(contract, dict) and contract.get("declared") is not None:
            realised = sum(1 for chain, _ in residue_order if chain == binder_chain)
            backbone.update(binder_length_contract=contract, realised_binder_length=realised,
                            binder_length_status=length_status(contract.get("declared"),
                                                               contract.get("effective"), realised))
        backbones.append(backbone)
    if not backbones:
        raise ValueError("No generated backbones to import")
    atomic_json(task_directory / "backbones.json", backbones)
    return backbones


def _build_candidate_row(manifest, backbones_file, run, backbone, contract, *, sequence,
                         design_method, mpnn_score, mpnn_header, id_scope, display_id):
    if "/" in sequence:
        raise ValueError("Expected one designed binder chain without chain delimiter")
    framework_valid = all(int(p) <= len(sequence) and sequence[int(p) - 1] == aa for p, aa in backbone["fixed_framework"].items())
    optimization = backbone.get("optimization_contract")
    if optimization and (len(sequence) != len(backbone["parent_sequence"]) or not framework_valid):
        raise ValueError("Local optimization changed residues outside its recorded parent mask")
    candidate_id = str(uuid.uuid5(uuid.UUID(manifest["run_uid"]), id_scope))
    realised = len(sequence)
    status = length_status(contract["declared"], contract["effective"], realised)
    risk_flags = [DECLARED_LENGTH_NOT_REALISED] if status == DECLARED_LENGTH_NOT_REALISED else []
    row = {"candidate_id": candidate_id, "display_id": display_id,
           "run_uid": manifest["run_uid"], "target_id": manifest["target_id"], "molecule_type": manifest["molecule_type"],
           "branch_id": backbone["branch_id"], "epitope_id": backbone["epitope_id"],
           "parent_backbone_id": backbone["parent_backbone_id"], "generator": backbone["generator"],
           "sequence_design_method": design_method, "strategy_version": backbone["strategy_version"],
           "sequence": sequence, "binder_length": realised, "mpnn_score": mpnn_score,
           "declared_binder_length": contract["declared"],
           "effective_binder_length": contract["effective"],
           "realised_binder_length": realised,
           "binder_length_source": contract["source"],
           "binder_length_fallback_used": contract["fallback_used"],
           "binder_length_status": status,
           "framework_valid": framework_valid, "risk_flags": risk_flags, "rejection_reasons": [],
           "evaluation_status": "UNEVALUATED", "gate_status": "NOT_EVALUATED", "selected": False,
           "budget_covered": True, "backbone_artifact": backbone["source_pdb"],
           "backbone_metadata": str(backbones_file.relative_to(run)),
           "binder_chain": backbone["binder_chain"], "mpnn_header": mpnn_header}
    if optimization:
        mutations = [i for i, (old, new) in enumerate(zip(backbone["parent_sequence"], sequence, strict=True), 1) if old != new]
        row.update(parent_candidate_id=backbone["parent_candidate_id"], parent_run_uid=backbone["parent_run_uid"],
                   optimization_contract=optimization, optimization_positions=backbone["design_positions"],
                   mutated_positions=mutations, unchanged_parent=not mutations)
    return row


def import_sequences(run, task_directory, collected, backbones_file):
    manifest = json.loads((run / "manifest.json").read_text())
    backbones = json.loads(backbones_file.read_text())
    extracted = unpack(collected / "outputs.tar.gz", task_directory / "upstream")
    exec_spec = {}
    exec_file = collected / "execution.json"
    if exec_file.is_file():
        try:
            exec_spec = (json.loads(exec_file.read_text()).get("spec") or {})
        except (OSError, ValueError, TypeError):
            exec_spec = {}
    mpnn_variant = exec_spec.get("mpnn_variant")
    mpnn_model_name = str(exec_spec.get("model_name") or "v_48_020")
    if mpnn_variant == "abmpnn":
        mpnn_design_method = f"AbMPNN-{mpnn_model_name}"
    elif mpnn_variant == "soluble_mpnn":
        mpnn_design_method = f"SolubleMPNN-{mpnn_model_name}"
    else:
        mpnn_design_method = f"ProteinMPNN-{mpnn_model_name}"
    rows = []
    for backbone in backbones:
        contract = resolve_length_contract(run, backbone, manifest)
        name = Path(backbone["mpnn_pdb"]).stem
        fasta = (task_directory / "upstream/output/seqs" / (name + ".fa")).resolve()
        if fasta not in extracted:
            raise ValueError("Current ProteinMPNN archive is missing a declared backbone FASTA")
        records = fasta_records(fasta.read_text())
        tag = backbone.get("hit_expansion_tag")
        mpnn_sequences = {seq for _, seq in records[1:]}
        codesigned = backbone.get("codesigned_sequence")
        is_masked_opt = bool(backbone.get("optimization_contract") or manifest.get("sequence_optimization"))
        if not is_masked_opt and backbone.get("generator") in {"rfd4_proteina", "rfd4_proteina_partial", "bindcraft2"} and codesigned and codesigned not in mpnn_sequences:
            is_bc2 = backbone.get("generator") == "bindcraft2"
            tag_prefix = "bc2-s00" if is_bc2 else "rfd4-s00"
            design_method = "BindCraft2-codesign" if is_bc2 else "RFD4-Proteina-codesign"
            ref_header = records[0][0] if records else design_method
            ref_score = re.search(r"(?:^|,\s*)score=([-+\d.eE]+)", ref_header)
            id_scope = f"{backbone['parent_backbone_id']}:{tag}:{tag_prefix}:{codesigned}" if tag else f"{backbone['parent_backbone_id']}:{tag_prefix}:{codesigned}"
            display_id = f"{backbone['display_id']}-{tag}-{tag_prefix}" if tag else f"{backbone['display_id']}-{tag_prefix}"
            rows.append(_build_candidate_row(
                manifest, backbones_file, run, backbone, contract,
                sequence=codesigned,
                design_method=design_method,
                mpnn_score=float(ref_score[1]) if ref_score else None,
                mpnn_header=ref_header,
                id_scope=id_scope,
                display_id=display_id,
            ))
        # First FASTA entry is the fixed input sequence, never a newly generated candidate.
        for index, (header, sequence) in enumerate(records[1:], 1):
            score = re.search(r"(?:^|,\s*)score=([-+\d.eE]+)", header)
            if not score or "/" in sequence:
                raise ValueError("Expected one designed binder chain with a ProteinMPNN score")
            id_scope = f"{backbone['parent_backbone_id']}:{tag}:{index}:{sequence}" if tag else f"{backbone['parent_backbone_id']}:{index}:{sequence}"
            display_id = f"{backbone['display_id']}-{tag}-s{index:02d}" if tag else f"{backbone['display_id']}-s{index:02d}"
            rows.append(_build_candidate_row(
                manifest, backbones_file, run, backbone, contract,
                sequence=sequence,
                design_method=mpnn_design_method,
                mpnn_score=float(score[1]),
                mpnn_header=header,
                id_scope=id_scope,
                display_id=display_id,
            ))
    if not rows:
        raise ValueError("No generated sequences to import")
    pq.write_table(pa.Table.from_pylist(rows), task_directory / "part_metrics.parquet")
    atomic_json(task_directory / "candidates.json", rows)
    declared = sorted({row["declared_binder_length"] for row in rows if row["declared_binder_length"] is not None})
    effective = sorted({row["effective_binder_length"] for row in rows if row["effective_binder_length"] is not None})
    failed = [row["candidate_id"] for row in rows if row["binder_length_status"] == DECLARED_LENGTH_NOT_REALISED]
    label = DECLARED_LENGTH_NOT_REALISED if failed else "REALISED_OR_UNDECLARED"
    atomic_json(task_directory / "binder_length_realisation.json", {
        "contract": "binder_length_realisation_v1",
        "label": label,
        "declared_binder_length": declared[0] if len(declared) == 1 else declared or None,
        "effective_binder_length": effective[0] if len(effective) == 1 else effective or None,
        "sources": sorted({row["binder_length_source"] for row in rows if row["binder_length_source"]}),
        "candidate_count": len(rows),
        "realised_length_counts": {str(length): sum(1 for row in rows if row["realised_binder_length"] == length)
                                   for length in sorted({row["realised_binder_length"] for row in rows})},
        "not_realised_candidate_ids": failed,
        "candidates": [{"candidate_id": row["candidate_id"], "parent_backbone_id": row["parent_backbone_id"],
                        "realised_binder_length": row["realised_binder_length"],
                        "binder_length_status": row["binder_length_status"]} for row in rows],
        "fail_closed": bool(failed)})
    if failed:
        raise ValueError(
            f"{DECLARED_LENGTH_NOT_REALISED}: declared binder length {declared or 'unknown'} was not realised "
            f"(effective {effective or 'unknown'}, realised "
            f"{sorted({row['realised_binder_length'] for row in rows})}); all {len(rows)} rows are retained in "
            "candidates.json, part_metrics.parquet and binder_length_realisation.json under this label")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["backbones", "sequences"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task-directory", type=Path, required=True)
    parser.add_argument("--collected", type=Path, required=True, help="Collected artifacts directory containing execution.json and outputs.tar.gz")
    parser.add_argument("--epitope-id")
    parser.add_argument("--branch-id")
    parser.add_argument("--strategy-version", type=int, default=1)
    parser.add_argument("--backbones", type=Path)
    args = parser.parse_args()
    if args.kind == "backbones":
        result = import_backbones(args.run.resolve(), args.task_directory.resolve(), args.collected.resolve(), args.epitope_id, args.branch_id, args.strategy_version)
    else:
        result = import_sequences(args.run.resolve(), args.task_directory.resolve(), args.collected.resolve(), args.backbones.resolve())
    print(json.dumps({"count": len(result), "directory": str(args.task_directory)}))

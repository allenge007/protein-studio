"""SIFTS residue maps and reproducible target/design/assembly views for S1."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import gemmi
import numpy as np
import requests
import yaml

from src.core.utils import atomic_json, timestamp
from .context import dossier_directory
from .steric_context import annotate_plan, resolve as resolve_steric_context
from .glycan_declaration import apply_glycan_declaration


def retrieve(url, path):
    metadata = path.with_suffix(path.suffix + ".source.json")
    if path.exists() and metadata.exists():
        return path
    response = requests.get(url, timeout=(15, 90))
    response.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(response.content)
    temporary.replace(path)
    atomic_json(metadata, {"source_url": url, "retrieved_at": timestamp(),
                          "sha256": hashlib.sha256(response.content).hexdigest()})
    return path


def sifts_rows(path, accession):
    root = ET.fromstring(gzip.decompress(path.read_bytes()))
    rows = []
    for residue in root.findall(".//{*}residue"):
        references = residue.findall("{*}crossRefDb")
        pdb = next((r.attrib for r in references if r.get("dbSource") == "PDB"), None)
        uniprot = next((r.attrib for r in references if r.get("dbSource") == "UniProt"
                        and r.get("dbAccessionId") == accession), None)
        if not pdb or not uniprot:
            continue
        match = re.fullmatch(r"(-?\d+)([A-Za-z]?)", pdb["dbResNum"])
        if not match and pdb["dbResNum"] not in {"null", "?", "."}:
            raise ValueError(f"Unrecognised SIFTS author residue number: {pdb['dbResNum']}")
        rows.append(dict(auth_chain=pdb["dbChainId"], auth_seq_id=int(match[1]) if match else None,
                         insertion_code=match[2] if match else "",
                         label_seq_id=int(residue.get("dbResNum")), uniprot_id=accession,
                         uniprot_position=int(uniprot["dbResNum"]), amino_acid=uniprot["dbResName"],
                         pdb_residue_name=pdb["dbResName"]))
    return rows


def coordinate_rows(rows, cif_path):
    """Keep the source label/auth identities, including mapped but unobserved residues."""
    block = gemmi.cif.read(str(cif_path)).sole_block()
    scheme = block.find("_pdbx_poly_seq_scheme.", ["asym_id", "pdb_strand_id", "seq_id"])
    labels = {(r[1], int(r[2])): r[0] for r in scheme}
    structure = gemmi.read_structure(str(cif_path))
    observed = {(c.name, r.seqid.num, r.seqid.icode.strip()): (r.subchain, gemmi.find_tabulated_residue(r.name).one_letter_code)
                for c in structure[0] for r in c if r.het_flag == "A" and any(a.name == "CA" for a in r)}
    result = []
    for row in rows:
        key = (row["auth_chain"], row["auth_seq_id"], row["insertion_code"])
        atom_record = observed.get(key)
        label = labels.get((row["auth_chain"], row["label_seq_id"]), atom_record[0] if atom_record else None)
        if label is None:
            # An asymmetric-unit chain omitted from this assembly is not part of its map.
            continue
        result.append({**row, "auth_asym_id": row["auth_chain"], "label_asym_id": label,
                       "observed": key in observed, "observed_amino_acid": atom_record[1] if atom_record else None,
                       "sequence_matches_uniprot": atom_record[1] == row["amino_acid"] if atom_record else None})
    return result


def write_tsv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def coordinates(residue):
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for a in residue if a.element.name not in {"H", "D"}], dtype=float)


def make_view(residues, positions, name):
    structure = gemmi.Structure()
    structure.name = name
    model, chain = gemmi.Model("1"), gemmi.Chain("A")
    for position in sorted(positions):
        residue = residues[position].clone()
        residue.seqid = gemmi.SeqId(position, " ")
        residue.label_seq = position
        residue.subchain = "A"
        chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    return structure


def write_atom_scope_declaration(view_path, chains):
    """Declare the atom set of one emitted design view next to the view file.

    A view that passes only N,CA,C,O per residue must say so, or a later census
    reports backbone-atom minima as if they were heavy-atom contacts.  The
    declaration is pinned to the view file by its sha256 and written atomically
    with the same JSON helper used for every other frozen record.
    """
    from .epitope_contacts import chain_atom_scope

    view_path = Path(view_path)
    declaration = {"contract": "design_view_atom_scope_v1",
                   "view_file": view_path.name,
                   "view_sha256": hashlib.sha256(view_path.read_bytes()).hexdigest(),
                   "chains": {name: chain_atom_scope(chain) for name, chain in chains}}
    target = view_path.with_name(view_path.stem + ".atom_scope.json")
    atomic_json(target, declaration)
    return declaration


def prepare(run: Path, plan: dict, plan_path: Path | None = None):
    output = dossier_directory(run, plan["strategy_version"])
    output.mkdir(parents=True, exist_ok=True)
    sources = output / "sources/s1"
    pdb_id, chain_id = plan["reference_pdb"].lower(), plan["reference_chain"]
    accession = plan["uniprot_id"]
    # SIFTS commonly uses the canonical accession without the explicit -1 suffix.
    mapping_accession = accession.removesuffix("-1")
    uni_path = retrieve(f"https://rest.uniprot.org/uniprotkb/{accession}.fasta", sources / f"{accession}.fasta")
    canonical = "".join(line.strip() for line in uni_path.read_text().splitlines() if not line.startswith(">"))
    start, end = map(int, plan["evaluation_range"])
    if not 1 <= start <= end <= len(canonical):
        raise ValueError("Evaluation range is outside the explicitly retrieved isoform")
    manifest = json.loads((run / "manifest.json").read_text())
    from src.core.config import effective_profile_config
    campaign = effective_profile_config(manifest)
    target_config = campaign.get("targets", {}).get(manifest["target_id"], {})
    expected_range = target_config.get("construct_range")
    if expected_range and list(expected_range) != [start, end]:
        raise ValueError("Evaluation scope differs from the frozen campaign; change it only through a recorded scientific decision")
    sequence = canonical[start - 1:end]
    (output / "target.fasta").write_text(f">{accession}/{start}-{end}\n{sequence}\n")
    prediction_chains = plan["evaluation_chains"]
    atomic_json(output / "target_input.json", {"uniprot_id": accession, "residue_range": [start, end],
                "chains": [{"id": name, "sequence": sequence, "msa": "target_cached.a3m"} for name in prediction_chains],
                "templates": False, "scope_source": "frozen campaign and S1 preparation plan"})
    source = retrieve(f"https://files.rcsb.org/download/{pdb_id.upper()}.cif", sources / f"{pdb_id}.cif")
    mapping = retrieve(f"https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/{pdb_id}.xml.gz", sources / f"{pdb_id}-sifts.xml.gz")
    rows = coordinate_rows(sifts_rows(mapping, mapping_accession), source)
    structure = gemmi.read_structure(str(source))
    chain = structure[0][chain_id]
    residues, mapped = {}, []
    for row in rows:
        if row["auth_chain"] != chain_id:
            continue
        pos = row["uniprot_position"]
        if not start <= pos <= end:
            continue
        if canonical[pos - 1] != row["amino_acid"]:
            raise ValueError(f"SIFTS/isoform identity mismatch at {accession}:{pos}")
        residue = next((r for r in chain if r.seqid.num == row["auth_seq_id"] and
                        r.seqid.icode.strip() == row["insertion_code"] and r.het_flag == "A"), None)
        observed = residue is not None and any(a.name == "CA" for a in residue)
        mapped.append({**row, "construct_position": pos - start + 1, "observed": observed,
                       "tool_chain": "A", "tool_residue": pos, "source_pdb": pdb_id,
                       "chain_role": "evaluated_target", "view_chain": "A"})
        if observed:
            residues[pos] = residue
    if not residues:
        raise ValueError("No observed residues matched the chosen chain, accession and construct")
    context_chains = []
    for context_id in plan.get("design_context_chains", []):
        context = gemmi.Chain(context_id)
        source_chain = structure[0][context_id]
        for row in rows:
            if row["auth_chain"] != context_id or not start <= row["uniprot_position"] <= end:
                continue
            if canonical[row["uniprot_position"] - 1] != row["amino_acid"]:
                raise ValueError(f"SIFTS/isoform identity mismatch in context chain {context_id}")
            residue = next((r for r in source_chain if r.seqid.num == row["auth_seq_id"] and
                            r.seqid.icode.strip() == row["insertion_code"] and r.het_flag == "A"), None)
            observed = residue is not None and any(a.name == "CA" for a in residue)
            mapped.append({**row, "construct_position": row["uniprot_position"] - start + 1,
                           "observed": observed, "tool_chain": context_id,
                           "tool_residue": row["uniprot_position"], "source_pdb": pdb_id,
                           "chain_role": "design_context", "view_chain": context_id})
            if observed:
                copied = residue.clone()
                copied.seqid = gemmi.SeqId(row["uniprot_position"], " ")
                copied.label_seq = row["uniprot_position"]
                copied.subchain = context_id
                context.add_residue(copied)
        context_chains.append(context)
    view = make_view(residues, residues, "target_design_view")
    for context in context_chains:
        view[0].add_chain(context.clone())
    view.setup_entities()
    assembly = plan["assembly"]
    assembly_pdb, assembly_id = assembly["pdb"].lower(), str(assembly["id"])
    assembly_path = retrieve(f"https://files.rcsb.org/download/{assembly_pdb.upper()}-assembly{assembly_id}.cif",
                             sources / f"{assembly_pdb}-assembly{assembly_id}.cif")
    full = gemmi.read_structure(str(assembly_path))
    full.remove_waters()
    exclude = set(assembly.get("exclude_auth_chains", []))
    for model in full:
        for i in reversed(range(len(model))):
            if model[i].name in exclude:
                del model[i]
    full.make_mmcif_document().write_file(str(output / "target_assembly_view.cif"))
    assembly_sifts = retrieve(f"https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/{assembly_pdb}.xml.gz",
                              sources / f"{assembly_pdb}-sifts.xml.gz")
    assembly_rows = [r for r in coordinate_rows(sifts_rows(assembly_sifts, mapping_accession), assembly_path)
                     if r["auth_chain"] not in exclude]
    steric = resolve_steric_context(plan, full, assembly_rows, mapped, residues, chain_id, start, end,
                                    assembly_pdb)
    for context_chain in steric["chains"]:
        view[0].add_chain(context_chain.clone())
    if steric["chains"]:
        view.setup_entities()
    annotate_plan(plan, steric["record"])
    glycan_rows = [r for r in assembly_rows if r.get("uniprot_position") is not None
                   and start <= r["uniprot_position"] <= end]
    declaration = apply_glycan_declaration(
        plan, full, glycan_rows, canonical, start, end, accession=accession,
        assembly_pdb=assembly_pdb, assembly_id=assembly_id, output=output, run=run)
    atomic_json(sources / "glycan_declaration.json", declaration)
    if plan_path is not None:
        plan_path = Path(plan_path)
        previous = json.loads(plan_path.read_text()) if plan_path.exists() else None
        if previous != plan:
            atomic_json(plan_path, plan)
    view.make_mmcif_document().write_file(str(output / "target_design_view.cif"))
    view.write_pdb(str(output / "target_design_view.pdb"))
    design_view_scope = write_atom_scope_declaration(
        output / "target_design_view.pdb", [(chain.name, chain) for chain in view[0]])
    design_view_scope_file = output / "target_design_view.atom_scope.json"
    write_tsv(output / "chain_map.tsv", mapped + steric["chain_map_rows"])
    write_tsv(output / "assembly_chain_map.tsv", steric["assembly_map_rows"])
    glycan_chains = set(plan["reference_glycan_auth_chains"])
    sugars = [(c.name, r, coordinates(r)) for c in structure[0] if c.name in glycan_chains for r in c
              if gemmi.find_tabulated_residue(r.name).kind in {gemmi.ResidueKind.PYR, gemmi.ResidueKind.KET}]
    epitopes = []
    for epitope in plan["epitopes"]:
        selected = set(epitope["uniprot_residues"])
        missing = sorted(selected - residues.keys())
        if missing:
            raise ValueError(f"Epitope {epitope['epitope_id']} has unobserved residues: {missing}")
        # Explicit contiguous crop boundaries prevent a cut surface being mistaken for native sequence.
        crop_start, crop_end = epitope["crop_range"]
        crop = {p for p in residues if crop_start <= p <= crop_end}
        if not selected.issubset(crop):
            raise ValueError("Crop does not contain the chosen epitope")
        directory = output / "epitopes" / epitope["epitope_id"]
        directory.mkdir(parents=True, exist_ok=True)
        cropped = make_view(residues, crop, epitope["epitope_id"])
        for context in context_chains:
            cropped[0].add_chain(context.clone())
        for context_chain in steric["chains"]:
            cropped[0].add_chain(context_chain.clone())
        cropped.setup_entities()
        cropped.write_pdb(str(directory / "target.pdb"))
        cropped.make_mmcif_document().write_file(str(directory / "target.cif"))
        write_atom_scope_declaration(directory / "target.pdb",
                                     [(chain.name, chain) for chain in cropped[0]])
        distances = []
        for pos in sorted(selected):
            xyz = coordinates(residues[pos])
            if sugars:
                distance, sugar_chain, sugar = min(((float(np.linalg.norm(xyz[:, None] - atoms[None, :], axis=2).min()), c, r)
                                                   for c, r, atoms in sugars if len(atoms)), key=lambda item: item[0])
                distances.append({"uniprot_position": pos, "distance_A": distance,
                                  "glycan_chain": sugar_chain, "glycan_residue": str(sugar.seqid), "component": sugar.name})
        cut_neighbors = sorted(p for p in selected if min(p - crop_start, crop_end - p) < 5)
        entry = {**epitope, "tool_chain": "A", "tool_numbering": "UniProt positions", "observed_crop_positions": sorted(crop),
                 "crop_missing_positions": sorted(set(range(crop_start, crop_end + 1)) - crop),
                 "cut_surface_risk_residues": cut_neighbors, "reference_glycan_distances": distances,
                 "steric_context_chains": [chain.name for chain in steric["chains"]],
                 "glycan_caveat": "Reference-coordinate sugars only; missing occupancy and glycan conformations remain untested",
                 "design_pdb": str((directory / "target.pdb").relative_to(run)),
                 "atom_scope_file": str((directory / "target.atom_scope.json").relative_to(run))}
        epitopes.append(entry)
    (output / "epitopes.yaml").write_text(yaml.safe_dump({"strategy_version": plan["strategy_version"], "epitopes": epitopes}, sort_keys=False))
    result = {"status": "STRUCTURES_PREPARED", "prepared_at": timestamp(), "plan": plan,
              "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(), "evaluation_length": len(sequence),
              "observed_target_residues": len(residues), "unobserved_positions": sorted(set(range(start, end + 1)) - residues.keys()),
              "assembly_chains": [c.name for c in full[0]], "msa_status": "NOT_PREPARED",
              "steric_context": steric["record"],
              "design_view_atom_scope": {"contract": design_view_scope["contract"],
                                          "file": str(design_view_scope_file.relative_to(run)),
                                          "view_sha256": design_view_scope["view_sha256"],
                                          "chains": {name: {"kind": scope["kind"],
                                                             "residue_count": scope["residue_count"]}
                                                      for name, scope in design_view_scope["chains"].items()}}}
    atomic_json(output / "preparation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.run.resolve(), json.loads(args.plan.read_text()), plan_path=args.plan), indent=2))

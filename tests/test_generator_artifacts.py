"""Small contract fixtures, not scientific inference validation."""
import json
import pickle
import tarfile
import uuid
import pytest

import gemmi

from src.science.generators.artifacts import import_backbones, import_sequences


def write_structure(path, chains):
    structure, model = gemmi.Structure(), gemmi.Model("1")
    for name, residues in chains.items():
        chain = gemmi.Chain(name)
        for number, amino_acid in residues:
            residue = gemmi.Residue()
            residue.name, residue.seqid, residue.het_flag = amino_acid, gemmi.SeqId(number, " "), "A"
            atom = gemmi.Atom()
            atom.name, atom.element = "CA", gemmi.Element("C")
            atom.pos = gemmi.Position(number * 3.8, len(model) * 10, 0)
            residue.add_atom(atom)
            chain.add_residue(residue)
        model.add_chain(chain)
    structure.add_model(model)
    structure.write_pdb(str(path))


def test_rfdiffusion_receptor_map_excludes_all_target_chains_and_retains_lineage(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"run_uid": str(uuid.uuid4())}))
    output = tmp_path / "output"
    output.mkdir()
    pdb = output / "backbone_42.pdb"
    write_structure(pdb, {"A": [(1, "GLY"), (2, "GLY")], "B": [(1, "ALA")], "C": [(1, "SER")]})
    trb = {"con_hal_pdb_idx": [], "complex_con_hal_pdb_idx": [("X", 3), ("Y", 4)],
           "complex_con_hal_idx0": [2, 3],
           "complex_con_ref_pdb_idx": [("A", 105), ("C", 185)]}
    pdb.with_suffix(".trb").write_bytes(pickle.dumps(trb))
    collected = tmp_path / "collected"
    collected.mkdir()
    (collected / "execution.json").write_text(json.dumps({"adapter": "rfdiffusion"}))
    with tarfile.open(collected / "outputs.tar.gz", "w:gz") as archive:
        for file in output.iterdir():
            archive.add(file, arcname="output/" + file.name)
    first = import_backbones(tmp_path, tmp_path / "task1", collected, "E1", "E1-r1", 1)[0]
    second = import_backbones(tmp_path, tmp_path / "task2", collected, "E1", "E1-r1", 1)[0]
    assert first["binder_chain"] == "A" and first["design_positions"] == [1, 2]
    assert first["parent_backbone_id"] == second["parent_backbone_id"]
    assert [(m["target_tool_chain"], m["target_uniprot_position"]) for m in first["chain_map"] if "target_tool_chain" in m] == [("A", 105), ("C", 185)]
    assert first["parent_backbone_id"] in first["mpnn_pdb"]
    # Old retry files may remain for evidence; only the current archive is input.
    stale = tmp_path / "task1/upstream/output/backbone_99.pdb"
    stale.write_text(pdb.read_text())
    assert len(import_backbones(tmp_path, tmp_path / "task1", collected, "E1", "E1-r1", 1)) == 1
    assert stale.exists()
    with tarfile.open(collected / "outputs.tar.gz", "w:gz") as archive:
        archive.add(pdb, arcname="output/" + pdb.name)
    with pytest.raises(ValueError, match="missing its backbone TRB"):
        import_backbones(tmp_path, tmp_path / "task1", collected, "E1", "E1-r1", 1)


def test_sequence_import_does_not_use_fasta_left_by_an_older_job(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"run_uid": str(uuid.uuid4())}))
    backbones = tmp_path / "backbones.json"
    backbones.write_text(json.dumps([{"mpnn_pdb": "backbone.pdb"}]))
    stale = tmp_path / "task/upstream/output/seqs/backbone.fa"
    stale.parent.mkdir(parents=True)
    stale.write_text(">input\nAAA\n>sample, score=-1.0\nACD\n")
    collected = tmp_path / "collected"
    collected.mkdir()
    with tarfile.open(collected / "outputs.tar.gz", "w:gz"):
        pass
    with pytest.raises(ValueError, match="missing a declared backbone FASTA"):
        import_sequences(tmp_path, tmp_path / "task", collected, backbones)
    assert stale.exists()


def test_masked_children_retain_parent_lineage_and_reject_off_mask_changes(tmp_path):
    (tmp_path/"manifest.json").write_text(json.dumps({"run_uid":str(uuid.uuid4()),"target_id":"IL7RA","molecule_type":"minibinder"}))
    backbone={"mpnn_pdb":"backbone.pdb","source_pdb":"backbone.pdb","parent_backbone_id":"bb","display_id":"P",
              "branch_id":"local","epitope_id":"E","generator":"rfdiffusion","binder_chain":"B","strategy_version":1,
              "fixed_framework":{"1":"A","3":"D"},"design_positions":[2],"parent_sequence":"ACD",
              "parent_candidate_id":"parent","parent_run_uid":"owner","optimization_contract":"masked_parent_optimization_v1"}
    path=tmp_path/"backbones.json";path.write_text(json.dumps([backbone]))
    collected=tmp_path/"collected";collected.mkdir()
    fasta=tmp_path/"backbone.fa"
    def write(sequence):
        fasta.write_text(">input\nACD\n>sample, score=1.0\n"+sequence+"\n")
        with tarfile.open(collected/"outputs.tar.gz","w:gz") as archive:archive.add(fasta,arcname="output/seqs/backbone.fa")
    write("AED")
    row=import_sequences(tmp_path,tmp_path/"task",collected,path)[0]
    assert row["parent_candidate_id"]=="parent" and row["mutated_positions"]==[2]
    write("CED")
    with pytest.raises(ValueError,match="outside its recorded parent mask"):
        import_sequences(tmp_path,tmp_path/"task",collected,path)


def test_masked_optimization_skips_ancestral_codesigned_sequence(tmp_path):
    for gen in ("rfd4_proteina", "bindcraft2"):
        sub = tmp_path / gen
        sub.mkdir()
        (sub / "manifest.json").write_text(json.dumps({
            "run_uid": str(uuid.uuid4()), "target_id": "TNFR1", "molecule_type": "VHH",
            "sequence_optimization": {"contract": "masked_parent_optimization_v1"},
        }))
        backbone = {
            "mpnn_pdb": "backbone.pdb", "source_pdb": "backbone.pdb", "parent_backbone_id": "bb",
            "display_id": "P", "branch_id": "local", "epitope_id": "E", "generator": gen,
            "binder_chain": "B", "strategy_version": 1, "fixed_framework": {"1": "A", "3": "D"},
            "design_positions": [2], "parent_sequence": "ACD",
            "codesigned_sequence": "ZZZ",  # Ancestral sequence differs outside mask (pos 1, 3)
            "parent_candidate_id": "parent", "parent_run_uid": "owner",
            "optimization_contract": "masked_parent_optimization_v1",
        }
        path = sub / "backbones.json"
        path.write_text(json.dumps([backbone]))
        collected = sub / "collected"
        collected.mkdir()
        fasta = sub / "backbone.fa"
        fasta.write_text(">input\nACD\n>sample, score=1.0\nAED\n")
        with tarfile.open(collected / "outputs.tar.gz", "w:gz") as archive:
            archive.add(fasta, arcname="output/seqs/backbone.fa")
        rows = import_sequences(sub, sub / "task", collected, path)
        assert len(rows) == 1
        assert rows[0]["sequence"] == "AED"
        assert rows[0]["mutated_positions"] == [2]

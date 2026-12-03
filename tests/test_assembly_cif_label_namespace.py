"""Placed binders get independent mmCIF label namespaces without changing geometry."""
import gemmi
import pytest

from test_assembly_chain_attribution import scenario
from src.science.scoring.geometry import assembly_backcheck


@pytest.mark.parametrize("monomer", [False, True])
def test_binder_label_namespace_is_unique(tmp_path, monomer):
    prediction, epitope, policy = scenario(tmp_path, competing=("L",))
    dossier = tmp_path / "1_target_dossier"
    path = dossier / "target_assembly_view.cif"
    assembly = gemmi.read_structure(str(path))
    if monomer:
        del assembly[0]["L"]
    for index, chain in enumerate(assembly[0], 1):
        for seq, residue in enumerate(chain, 1):
            # Deliberately occupy Z in label space without occupying auth Z.
            residue.subchain = "Z" if chain.name == "B" else "L"
            residue.entity_id = str(index)
            residue.label_seq = seq
    assembly.make_mmcif_document().write_file(str(path))
    result = assembly_backcheck(tmp_path, prediction, epitope, policy, tmp_path / "out")
    assert result["assembly_check_status"] == "PASS"
    assert result["assembly_binder_chains"] == {"B": "Z"}
    block = gemmi.cif.read_file(str(tmp_path / result["assembly_backcheck_path"])).sole_block()
    rows = block.find(["_atom_site.label_asym_id", "_atom_site.label_seq_id",
                       "_atom_site.auth_asym_id", "_atom_site.label_entity_id"])
    owners, labels, entities = {}, {}, {}
    for label, seq, auth, entity in rows:
        owners.setdefault((label, seq), set()).add(auth)
        labels.setdefault(auth, set()).add(label)
        entities.setdefault(auth, set()).add(entity)
    assert all(len(auths) == 1 for auths in owners.values())
    assert labels["Z"].isdisjoint(labels["B"])
    assert entities["Z"].isdisjoint(entities["B"])
    assert entities["Z"] <= set(block.find_values("_entity.id"))
    assert labels["B"] == {"Z"}
    assert ("L" in labels) != monomer

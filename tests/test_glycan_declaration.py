"""S1 writes the gate-read glycan declaration from recorded evidence, never from prose.

The three fields read by the frozen G3 check are `assembly.glycan_residues`,
`assembly.glycan_coverage` and `assembly.glycan_coverage_evidence`. These are contract
tests for the deterministic S1 writer: observed target-attached sugars are declared with
attachment/site/source provenance, an explicit authored declaration is preserved, stubs
are never upgraded to `complete`, and a derived coverage is never `not_applicable`:
`not_applicable` is only carried through from an explicit authored declaration, because
the unchanged G3 gate turns it into a PASS and an empty annotations list cannot establish
that a construct has no applicable glycan (unannotated O-linked, C-mannosylation,
glycation, host glycoforms and contest occupancy stay unresolved). No gate, scoring
threshold or reference answer is exercised or changed here.
"""
import json

import gemmi

from src.science.target.glycan_declaration import GLYCAN_DECLARATION_CONTRACT, glycan_declaration


def _atom(name, point, element):
    atom = gemmi.Atom()
    atom.name, atom.element = name, gemmi.Element(element)
    atom.pos = gemmi.Position(*point)
    return atom


def _polymer_residue(name, seqid, nd2=None):
    residue = gemmi.Residue()
    residue.name, residue.seqid = name, gemmi.SeqId(seqid, " ")
    residue.het_flag = "A"
    for atom in (_atom("N", (0, 3.5, 1.2), "N"), _atom("CA", (0, 2.5, 1.2), "C"),
                 _atom("C", (0, 2.5, 2.4), "C"), _atom("O", (0, 3.2, 3.0), "O")):
        residue.add_atom(atom)
    if nd2 is not None:
        residue.add_atom(_atom("ND2", nd2, "N"))
    return residue


def _sugar_residue(name, seqid, c1, extra=()):
    residue = gemmi.Residue()
    residue.name, residue.seqid = name, gemmi.SeqId(seqid, " ")
    residue.het_flag = "H"
    residue.add_atom(_atom("C1", c1, "C"))
    residue.add_atom(_atom("C2", (c1[0] + 1.4, c1[1], c1[2]), "C"))
    for atom in extra:
        residue.add_atom(atom)
    return residue


def structure(chain_residues):
    model = gemmi.Model("1")
    for chain_name, residues in chain_residues:
        chain = gemmi.Chain(chain_name)
        for residue in residues:
            chain.add_residue(residue)
        model.add_chain(chain)
    result = gemmi.Structure()
    result.add_model(model)
    return result


def assembly_rows(positions, chain="A", first=1):
    return [{"auth_chain": chain, "auth_seq_id": first + index, "insertion_code": "",
             "uniprot_position": position, "observed": True}
            for index, position in enumerate(positions)]


def uniprot(features=(), accession="P12345"):
    return {"primaryAccession": accession, "features": [
        {"type": "Glycosylation",
         "location": {"start": {"value": position}, "end": {"value": position}},
         "description": description, "featureId": f"CARBOHYD-{index}"}
        for index, (position, description) in enumerate(features)]}


def declare(plan, target, rows, sequence, start, end, record=None, source="sources/uniprot.json"):
    return glycan_declaration(
        plan, target, rows, sequence, start, end, accession="P12345", assembly_pdb="1abc",
        assembly_id="1", uniprot_record=record, uniprot_source=source if record else None)


PLAIN = "AAAAAGAAAAAGAAAAAA"
WITH_SEQUON = "AAAANASAAAAAGAAAAAA"


def test_observed_target_attached_sugar_is_declared_with_provenance_and_never_complete():
    asn = _polymer_residue("ASN", 3, nd2=(0, 0, 0))
    others = [_polymer_residue("ALA", i) for i in (1, 2, 4, 5, 6)]
    target = structure([("A", [others[0], others[1], asn, *others[2:]]),
                        ("B", [_sugar_residue("NAG", 1, (1.44, 0, 0))])])
    plan = {"assembly": {}, "reference_glycan_auth_chains": []}
    declaration = declare(plan, target, assembly_rows(range(10, 16)), PLAIN, 10, 15, uniprot())
    assembly = plan["assembly"]
    assert assembly["glycan_coverage"] == "partial"
    assert assembly["glycan_coverage_evidence"]["declaration_basis"] == GLYCAN_DECLARATION_CONTRACT
    assert assembly["glycan_coverage_evidence"]["resulting_coverage_value"] == "partial"
    assert assembly["glycan_residues_source"]["contract"] == GLYCAN_DECLARATION_CONTRACT
    row = assembly["glycan_residues"][0]
    assert (row["auth_chain"], row["auth_seq_id"], row["insertion_code"], row["residue_name"]) == ("B", 1, "", "NAG")
    assert row["attached_to_auth"] == "ASN A 3" and row["uniprot_site"] == 12
    assert row["attachment_kind"] == "protein" and row["attachment_min_distance_A"] == 1.44
    assert row["source"] == {"pdb": "1ABC", "assembly_id": "1", "view": "target_assembly_view.cif"}
    assert declaration["coverage"] == "partial" and declaration["coverage_action"] == "derived"
    assert declaration["census"]["target_attached_residue_count"] == 1
    assert assembly["glycan_coverage"] != "complete"
    assert declaration["coverage"] != "complete"


def test_distal_sugar_inherits_the_root_site_but_is_not_called_protein_attached():
    asn = _polymer_residue("ASN", 3, nd2=(0, 0, 0))
    others = [_polymer_residue("ALA", i) for i in (1, 2, 4, 5, 6)]
    first = _sugar_residue("NAG", 1, (1.44, 0, 0), extra=[_atom("O4", (4.2, 0, 0), "O")])
    second = _sugar_residue("NAG", 2, (5.58, 0, 0))
    target = structure([("A", [others[0], others[1], asn, *others[2:]]), ("B", [first, second])])
    plan = {"assembly": {}, "reference_glycan_auth_chains": ["B"]}
    declare(plan, target, assembly_rows(range(10, 16)), PLAIN, 10, 15, uniprot())
    rows = plan["assembly"]["glycan_residues"]
    assert [(row["auth_seq_id"], row["attachment_kind"]) for row in rows] == [(1, "protein"), (2, "glycan")]
    assert rows[1]["attached_to_auth"] is None and rows[1]["uniprot_site"] == 12
    assert rows[1]["attached_via"]["auth_seq_id"] == 1 and rows[1]["root_attached_to_auth"] == "ASN A 3"
    assert rows[1]["declared_glycan_auth_chain"] is True


def test_tnfa_style_o_linked_site_without_sequon_or_modelled_sugar_stays_unknown():
    # TNFA 77-233: no N-X-S/T sequon and no modelled sugar, but UniProt annotates O-GalNAc at
    # Ser80. Absence of N sequons/modelled sugars must not become a generic not_applicable.
    target = structure([("A", [_polymer_residue("ALA", i) for i in range(1, 9)])])
    plan = {"assembly": {}, "reference_glycan_auth_chains": []}
    declaration = declare(plan, target, assembly_rows(range(77, 85)), PLAIN, 77, 84,
                          uniprot([(80, "O-linked (GalNAc...) serine; in soluble form")]))
    assembly = plan["assembly"]
    assert assembly["glycan_coverage"] == "unknown"
    evidence = assembly["glycan_coverage_evidence"]
    assert evidence["n_linked_sequon_scan"] == {"pattern": "N-X-S/T with X != P",
                                                "sequence_range": [77, 84], "sites": [], "count": 0}
    assert [feature["begin"] for feature in evidence["uniprot_glycosylation_scan"]["features_in_construct"]] == [80]
    assert declaration["coverage"] != "not_applicable"
    assert "not_applicable" not in json.dumps(assembly)


def test_empty_annotations_resolve_unknown_never_not_applicable():
    # A retrieved UniProt record that is present but exposes no glycosylation feature in the
    # construct, no N-X-S/T sequon, no modelled sugar and no declared glycan chain must stay
    # unresolved: an empty annotations list cannot establish not_applicable, because the
    # unchanged G3 gate converts not_applicable with non-empty evidence into a glycan PASS
    # and unannotated O-linked/C-mannosylation/glycation/host glycoforms remain unknown.
    target = structure([("A", [_polymer_residue("ALA", i) for i in range(1, 9)])])
    plan = {"assembly": {}, "reference_glycan_auth_chains": []}
    declaration = declare(plan, target, assembly_rows(range(10, 18)), PLAIN, 10, 17, uniprot())
    evidence = plan["assembly"]["glycan_coverage_evidence"]
    assert plan["assembly"]["glycan_coverage"] == "unknown"
    assert declaration["coverage"] == "unknown"
    assert evidence["uniprot_glycosylation_scan"]["record_available"] is True
    assert evidence["uniprot_glycosylation_scan"]["in_construct_count"] == 0
    assert evidence["uniprot_glycosylation_scan"]["features_in_construct"] == []
    assert evidence["n_linked_sequon_scan"]["count"] == 0
    assert evidence["observed_target_attached_sugars"]["count"] == 0
    assert evidence["observed_sugar_residues_in_view"] == 0
    assert evidence["not_covered"]
    assert plan["assembly"]["glycan_coverage"] != "not_applicable"

    # A missing feature record likewise cannot exclude non-sequon glycosylation.
    missing = {"assembly": {}, "reference_glycan_auth_chains": []}
    declare(missing, target, assembly_rows(range(10, 18)), PLAIN, 10, 17, None)
    assert missing["assembly"]["glycan_coverage"] == "unknown"
    assert missing["assembly"]["glycan_coverage_evidence"]["uniprot_glycosylation_scan"]["record_available"] is False
    assert missing["assembly"]["glycan_coverage"] != "not_applicable"

    # A construct sequon keeps applicability unresolved.
    sequon = {"assembly": {}, "reference_glycan_auth_chains": []}
    declare(sequon, target, assembly_rows(range(1, 9)), WITH_SEQUON, 1, len(WITH_SEQUON), uniprot())
    assert sequon["assembly"]["glycan_coverage"] == "unknown"
    assert sequon["assembly"]["glycan_coverage_evidence"]["n_linked_sequon_scan"]["sites"] == [5]
    assert sequon["assembly"]["glycan_coverage"] != "not_applicable"

    # A sugar in the view without a measurable target attachment is still unresolved.
    loose = structure([("A", [_polymer_residue("ALA", i) for i in range(1, 9)]),
                       ("B", [_sugar_residue("NAG", 1, (40, 40, 40))])])
    unresolved = {"assembly": {}, "reference_glycan_auth_chains": []}
    declare(unresolved, loose, assembly_rows(range(10, 18)), PLAIN, 10, 17, uniprot())
    assert unresolved["assembly"]["glycan_coverage"] == "unknown"
    assert unresolved["assembly"]["glycan_residues"] == []
    assert unresolved["assembly"]["glycan_coverage_evidence"]["observed_sugar_residues_in_view"] == 1
    assert unresolved["assembly"]["glycan_coverage"] != "not_applicable"


def test_explicit_authored_not_applicable_is_preserved_but_never_derived():
    # The only path to not_applicable is an explicit, source-backed authored declaration;
    # a derived record that observes nothing must never produce it.
    target = structure([("A", [_polymer_residue("ALA", i) for i in range(1, 9)])])
    authored = {"assembly": {"glycan_coverage": "not_applicable",
                             "glycan_coverage_evidence": "dossier-wide sourced statement"},
                "reference_glycan_auth_chains": []}
    declare(authored, target, assembly_rows(range(10, 18)), PLAIN, 10, 17, uniprot())
    assert authored["assembly"]["glycan_coverage"] == "not_applicable"
    assert authored["assembly"]["glycan_coverage_evidence"] == "dossier-wide sourced statement"

    # Without that authored label the identical evidence stays unknown.
    derived = {"assembly": {}, "reference_glycan_auth_chains": []}
    declare(derived, target, assembly_rows(range(10, 18)), PLAIN, 10, 17, uniprot())
    assert derived["assembly"]["glycan_coverage"] == "unknown"
    assert derived["assembly"]["glycan_coverage"] != "not_applicable"


def test_authored_coverage_and_evidence_are_preserved_while_census_is_populated():
    asn = _polymer_residue("ASN", 3, nd2=(0, 0, 0))
    others = [_polymer_residue("ALA", i) for i in (1, 2, 4, 5, 6)]
    target = structure([("A", [others[0], others[1], asn, *others[2:]]),
                        ("B", [_sugar_residue("NAG", 1, (1.44, 0, 0))])])
    authored = {"glycan_coverage": "partial", "glycan_coverage_evidence": "recorded source statement"}
    plan = {"assembly": dict(authored), "reference_glycan_auth_chains": ["B"]}
    declare(plan, target, assembly_rows(range(10, 16)), PLAIN, 10, 15, uniprot())
    assert plan["assembly"]["glycan_coverage"] == "partial"
    assert plan["assembly"]["glycan_coverage_evidence"] == "recorded source statement"
    assert len(plan["assembly"]["glycan_residues"]) == 1


def test_authored_residue_list_is_not_rewritten():
    target = structure([("A", [_polymer_residue("ALA", i) for i in range(1, 9)])])
    authored = [{"auth_chain": "C", "auth_seq_id": 9, "insertion_code": "", "residue_name": "NAG",
                 "attached_to_auth": "ASN A 12", "uniprot_site": 12}]
    plan = {"assembly": {"glycan_coverage": "unknown", "glycan_coverage_evidence": "recorded",
                         "glycan_residues": authored}, "reference_glycan_auth_chains": []}
    declare(plan, target, assembly_rows(range(10, 18)), PLAIN, 10, 17, uniprot())
    assert plan["assembly"]["glycan_residues"] == authored
    assert plan["assembly"]["glycan_coverage"] == "unknown"
    assert "glycan_residues_source" not in plan["assembly"]

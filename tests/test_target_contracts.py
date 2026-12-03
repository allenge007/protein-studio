import gzip

import pytest

from src.science.target.prepare import sifts_rows
from src.science.target.msa import validate_a3m


def test_sifts_retains_author_insertion_and_construct_mapping(tmp_path):
    path = tmp_path / "fixture.xml.gz"
    path.write_bytes(gzip.compress(b'''<entry xmlns="urn:sifts"><residue dbResNum="9">
      <crossRefDb dbSource="PDB" dbChainId="B" dbResNum="42A" dbResName="GLY"/>
      <crossRefDb dbSource="UniProt" dbAccessionId="P12345" dbResNum="87" dbResName="G"/>
    </residue></entry>'''))
    row = sifts_rows(path, "P12345")[0]
    assert (row["auth_chain"], row["auth_seq_id"], row["insertion_code"], row["label_seq_id"], row["uniprot_position"]) == ("B", 42, "A", 9, 87)


def test_sifts_keeps_unobserved_uniprot_residues_without_inventing_author_numbers(tmp_path):
    path = tmp_path / "unobserved.xml.gz"
    path.write_bytes(gzip.compress(b'''<entry><residue dbResNum="2">
      <crossRefDb dbSource="PDB" dbChainId="A" dbResNum="null" dbResName="LEU"/>
      <crossRefDb dbSource="UniProt" dbAccessionId="O95150" dbResNum="72" dbResName="L"/>
      <residueDetail>Not_Observed</residueDetail>
    </residue></entry>'''))
    row = sifts_rows(path, "O95150")[0]
    assert row["uniprot_position"] == 72 and row["auth_seq_id"] is None
    assert row["label_seq_id"] == 2


def test_msa_keeps_insertions_but_rejects_wrong_query_or_column_count():
    assert len(validate_a3m(">query\nACDE\n>hit\nACqq-E\n", "ACDE")) == 2
    with pytest.raises(ValueError, match="exact"):
        validate_a3m(">query\nACD\n", "ACDE")
    with pytest.raises(ValueError, match="columns"):
        validate_a3m(">query\nACDE\n>hit\nAC--E\n", "ACDE")

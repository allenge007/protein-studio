from src.science.gate.selection import annotate_sequence_diversity, diverse_order


def test_real_annotation_fields_group_cdrs_without_removing_sequences():
    rows=[dict(candidate_id=cid,sequence=seq,molecule_type="VHH",official_cdr_spans=[[2,3]],
               official_cdr_numbering="anarcii_imgt",epitope_id="E",parent_backbone_id=cid,contest_score=score)
          for cid,seq,score in [("a","AAAA",.8),("b","CAAC",.7),("c","AGGA",.6)]]
    annotate_sequence_diversity(rows)
    assert rows[1]["sequence_diversity"]["representative_id"]=="a"
    assert rows[1]["sequence_diversity"]["nearest_cdr"]["similarity"]==1.0
    assert rows[1]["sequence_diversity"]["nearest_full_sequence"]["similarity"]==.5
    assert [r["candidate_id"] for r in diverse_order(rows)]==["a","b","c"]
    assert [r["candidate_id"] for r in diverse_order(rows,prefer_distinct_sequences=True)]==["a","c","b"]
    assert len(rows)==3 and not any("rejection_reasons" in r for r in rows)

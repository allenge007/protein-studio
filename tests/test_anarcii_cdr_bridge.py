"""Focused tests for the isolated ANARCII -> insertion-aware CDR bridge."""
from __future__ import annotations

import pytest

from src.science.scoring import anarcii_cdr_bridge as bridge
from src.science.scoring import anarcii_cdr_mapper as mapper

# A real 118-residue VHH-shaped query used only as a stable mapping input.
SEQUENCE = (
    "QVQLVESGGGLVQPGGSLRLSCAASGGDFSTYSLGWFRQAPGQGLEAVAAIDSGGEETYYADSVKGRF"
    "TISRDNSKNTLYLQMNSLRAEDTAVYYCAAGPGDLTEFLYWGQGTLVTVS"
)
assert len(SEQUENCE) == 118

# 128 IMGT positions minus 10 framework gaps = 118 query residues.
FRAMEWORK_GAPS = {10, 12, 41, 47, 68, 70, 72, 74, 76, 121}


def numbering_for(sequence: str, *, gaps=FRAMEWORK_GAPS, insertion_at=None):
    """Build an ANARCII-shaped IMGT numbering for ``sequence``.

    ``insertion_at=(111, 'GGS')`` reproduces ANARCII 2.0.8's odd-length CDR3
    ordering (111, 111A, 112B, 112A, 112).
    """
    numbering = []
    cursor = 0
    for position in range(1, 129):
        if position in gaps:
            numbering.append(((position, " "), "-"))
            continue
        numbering.append(((position, " "), sequence[cursor]))
        cursor += 1
        if insertion_at and position == insertion_at[0]:
            residues = insertion_at[1]
            if len(residues) != 3:
                raise ValueError("test helper supports the recorded 3-residue CDR3 case")
            labels = [(position, "A"), (position + 1, "B"), (position + 1, "A")]
            for label, residue in zip(labels, residues):
                numbering.append((label, sequence[cursor]))
                cursor += 1
    if cursor != len(sequence):
        raise ValueError(f"numbering consumed {cursor} of {len(sequence)} residues")
    return numbering


def payload(numbering, *, score=20.0, chain="H", error=None, scheme="imgt"):
    return {
        "numbering": numbering,
        "chain_type": chain,
        "score": score,
        "query_start": 0,
        "query_end": None if numbering is None else len(numbering),
        "error": error,
        "scheme": scheme,
    }


class FakeAnnotator:
    def __init__(self, results, *, raises=None):
        self.results = results
        self.raises = raises
        self.calls = []

    def number(self, sequences):
        self.calls.append(dict(sequences))
        if self.raises is not None:
            raise self.raises
        return self.results


def bundle(annotator, *, seq_type="vhh", model="shark", cutoff=24):
    return {
        "annotator": annotator,
        "requested_seq_type": seq_type,
        "resolved_model": model,
        "cutoff": cutoff,
        "cpu": True,
        "ncpu": 1,
        "mode": "accuracy",
        "annotator_origin": "injected_factory",
    }


def test_bridge_calls_annotator_once_and_maps_real_payload_shape():
    annotator = FakeAnnotator({"cand-1": payload(numbering_for(SEQUENCE))})
    report = bridge.bridge({"cand-1": SEQUENCE}, seq_type="antibody",
                           annotator_bundle=bundle(annotator, seq_type="antibody",
                                                   model="antibody", cutoff=15))
    assert annotator.calls == [{"cand-1": SEQUENCE}]
    assert report["runtime_available"] is True
    assert report["model"] == "antibody" and report["cutoff"] == 15
    assert report["status_counts"] == {"ANNOTATED": 1}
    record = report["records"]["cand-1"]
    assert record["status"] == "ANNOTATED"
    assert record["spans"] == [[25, 36], [52, 61], [96, 108]]
    assert record["cdr_length"] == 35
    assert record["cdr_residues"]["CDR1"]["length"] == 12
    assert record["roundtrip_ok"] is True and record["residue_count"] == 118
    assert record["official_cdr_numbering"] == "anarcii_imgt"
    assert record["official_cdr_tool"] == "ANARCII"
    assert record["official_cdr_spans"] == record["spans"]
    assert record["advisory_only"] is True
    assert record["gate_verdict"] is None
    assert record["eligibility_verdict"] is None
    assert record["novelty_verdict"] is None


def test_vhh_is_coerced_to_shark_model_and_cutoff_24():
    observed = {}

    def factory(**kwargs):
        observed.update(kwargs)
        return FakeAnnotator({"cand-1": payload(numbering_for(SEQUENCE), score=25.0)})

    bundle_vhh = bridge.load_annotator("vhh", factory=factory)
    assert observed["seq_type"] == "shark"
    assert bundle_vhh["resolved_model"] == "shark"
    assert bundle_vhh["cutoff"] == 24
    report = bridge.bridge({"cand-1": SEQUENCE}, seq_type="vhh",
                           annotator_bundle=bundle_vhh)
    assert report["status_counts"] == {"ANNOTATED": 1}
    assert report["records"]["cand-1"]["model"] == "shark"
    assert report["records"]["cand-1"]["cutoff"] == 24


def test_models_are_separate_and_same_score_can_pass_one_and_fail_the_other():
    numbering = numbering_for(SEQUENCE)
    payload_20 = payload(numbering, score=20.0)
    antibody = bridge.bridge(
        {"cand-1": SEQUENCE}, seq_type="antibody",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload_20}),
                                seq_type="antibody", model="antibody", cutoff=15))
    shark = bridge.bridge(
        {"cand-1": SEQUENCE}, seq_type="vhh",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload_20}),
                                seq_type="vhh", model="shark", cutoff=24))
    assert antibody["status_counts"] == {"ANNOTATED": 1}
    assert shark["status_counts"] == {"NOT_EVALUATED": 1}
    assert shark["records"]["cand-1"]["reasons"] == ["SCORE_BELOW_CUTOFF"]
    assert shark["records"]["cand-1"]["official_cdr_spans"] is None
    assert antibody["models_averaged"] is False and shark["models_averaged"] is False
    assert antibody["favorable_result_selected"] is False


def test_insertion_coded_cdr3_payload_maps_through_the_mapper():
    sequence = SEQUENCE[:105] + "GGS" + SEQUENCE[105:]
    assert len(sequence) == 121
    numbering = numbering_for(sequence, insertion_at=(111, "GGS"))
    report = bridge.bridge(
        {"cand-1": sequence}, seq_type="antibody",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload(numbering)}),
                                seq_type="antibody", model="antibody", cutoff=15))
    record = report["records"]["cand-1"]
    assert record["status"] == "ANNOTATED"
    assert record["residue_count"] == 121 and record["roundtrip_ok"] is True
    assert record["cdr_residues"]["CDR3"]["length"] == 16
    assert record["insertions_in_cdr"] == ["A", "B"]
    assert record["cdr_length"] == 38
    assert record["official_cdr_spans"] == record["spans"]


def test_runtime_unavailable_writes_not_evaluated_and_no_numbers(monkeypatch):
    def unavailable(*args, **kwargs):
        raise bridge.AnnotationRuntimeUnavailable("No module named 'anarcii'")

    monkeypatch.setattr(bridge, "load_annotator", unavailable)
    report = bridge.bridge({"cand-1": SEQUENCE}, seq_type="vhh")
    assert report["runtime_available"] is False
    assert report["status_counts"] == {"NOT_EVALUATED": 1}
    record = report["records"]["cand-1"]
    assert record["reasons"] == [bridge.RUNTIME_UNAVAILABLE]
    assert record["spans"] is None and record["cdr_length"] is None
    assert record["official_cdr_spans"] is None
    assert record["official_cdr_numbering"] is None
    assert report["annotator"]["reason"] == bridge.RUNTIME_UNAVAILABLE


def test_annotator_construction_failure_is_not_evaluated(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("model weights failed to load")

    monkeypatch.setattr(bridge, "load_annotator", broken)
    report = bridge.bridge({"cand-1": SEQUENCE}, seq_type="vhh")
    record = report["records"]["cand-1"]
    assert report["runtime_available"] is False
    assert record["status"] == "NOT_EVALUATED"
    assert record["reasons"] == [bridge.ANNOTATION_RUNTIME_ERROR]
    assert "model weights failed" in record["detail"]
    assert record["official_cdr_spans"] is None


def test_missing_payload_key_is_not_evaluated_not_a_proxy_annotation():
    report = bridge.bridge(
        {"cand-1": SEQUENCE, "cand-2": SEQUENCE}, seq_type="antibody",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload(numbering_for(SEQUENCE))}),
                                seq_type="antibody", model="antibody", cutoff=15))
    missing = report["records"]["cand-2"]
    assert missing["status"] == "NOT_EVALUATED"
    assert missing["reasons"] == [bridge.ANNOTATION_MISSING]
    assert missing["official_cdr_spans"] is None
    assert report["status_counts"] == {"ANNOTATED": 1, "NOT_EVALUATED": 1}


def test_annotator_exception_is_recorded_per_candidate():
    annotator = FakeAnnotator({}, raises=RuntimeError("model weight load failed"))
    report = bridge.bridge({"cand-1": SEQUENCE}, seq_type="antibody",
                           annotator_bundle=bundle(annotator, seq_type="antibody",
                                                   model="antibody", cutoff=15))
    record = report["records"]["cand-1"]
    assert record["status"] == "NOT_EVALUATED"
    assert record["reasons"] == [bridge.ANNOTATION_RUNTIME_ERROR]
    assert "weight load failed" in record["detail"]
    assert record["official_cdr_spans"] is None


def test_malformed_payloads_fail_closed_through_the_mapper():
    cases = [
        (payload(numbering_for(SEQUENCE), chain="F"), "CHAIN_TYPE_NOT_H"),
        (payload(numbering_for(SEQUENCE), scheme="kabat"), "ANNOTATION_SCHEME_NOT_IMGT"),
        (payload(None, error="Score less than cut off.", chain="F"), "ANNOTATION_ERROR"),
    ]
    for malformed, reason in cases:
        report = bridge.bridge(
            {"cand-1": SEQUENCE}, seq_type="antibody",
            annotator_bundle=bundle(FakeAnnotator({"cand-1": malformed}),
                                    seq_type="antibody", model="antibody", cutoff=15))
        record = report["records"]["cand-1"]
        assert record["status"] == "NOT_EVALUATED"
        assert reason in record["reasons"]
        assert record["official_cdr_spans"] is None


def test_sequence_roundtrip_mismatch_is_not_evaluated():
    swapped = SEQUENCE[:5] + SEQUENCE[6] + SEQUENCE[5] + SEQUENCE[7:]
    report = bridge.bridge(
        {"cand-1": swapped}, seq_type="antibody",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload(numbering_for(SEQUENCE))}),
                                seq_type="antibody", model="antibody", cutoff=15))
    record = report["records"]["cand-1"]
    assert record["status"] == "NOT_EVALUATED"
    assert "SEQUENCE_ROUNDTRIP_MISMATCH" in record["reasons"]
    assert record["official_cdr_spans"] is None


def test_official_novelty_fields_are_empty_for_not_evaluated():
    assert bridge.official_novelty_fields({"status": "NOT_EVALUATED"}) == {}
    annotated = bridge.bridge(
        {"cand-1": SEQUENCE}, seq_type="antibody",
        annotator_bundle=bundle(FakeAnnotator({"cand-1": payload(numbering_for(SEQUENCE))}),
                                seq_type="antibody", model="antibody", cutoff=15))
    fields = bridge.official_novelty_fields(annotated["records"]["cand-1"])
    assert fields["official_cdr_numbering"] == "anarcii_imgt"
    assert fields["official_cdr_tool"] == "ANARCII"
    assert fields["official_cdr_spans"] == [[25, 36], [52, 61], [96, 108]]


def test_unsupported_sequence_type_is_rejected():
    with pytest.raises(ValueError):
        bridge.resolve_model("tcr")
    with pytest.raises(ValueError):
        bridge.load_annotator("tcr", factory=lambda **kwargs: FakeAnnotator({}))


def test_bridge_rejects_empty_or_non_string_inputs():
    with pytest.raises(ValueError):
        bridge.bridge({}, seq_type="vhh")
    with pytest.raises(ValueError):
        bridge.bridge({"cand-1": ""}, seq_type="vhh")
    with pytest.raises(ValueError):
        bridge.bridge({"": SEQUENCE}, seq_type="vhh")


def test_vendored_mapper_is_the_recorded_insertion_aware_mapper():
    assert mapper.CUTOFFS == {"antibody": 15, "shark": 24, "tcr": 25}
    assert mapper.IMGT_CDR_RANGES == {"CDR1": (27, 38), "CDR2": (56, 65), "CDR3": (105, 117)}
    mapped = mapper.validate_and_map(payload(numbering_for(SEQUENCE)), SEQUENCE,
                                     model="antibody", cutoff=15)
    assert mapped["status"] == "ANNOTATED"

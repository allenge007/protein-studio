from src.science.scoring.prefilter import sequence_rules


def test_t0_does_not_turn_uncalibrated_scores_or_sequence_risks_into_rejections():
    row = {"sequence": "A" * 49 + "C", "mpnn_score": 100., "molecule_type": "minibinder", "framework_valid": True}
    result = sequence_rules(row, [40, 100], set())
    assert result["t0_pass"] and result["max_hydrophobic_window_fraction"] == 1.
    assert "ODD_CYSTEINE_COUNT" in result["risk_flags"]
    assert not sequence_rules(row, [40, 100], {row["sequence"]})["t0_pass"]


def test_t0_enforces_recorded_framework_and_explicit_track_constraints():
    row = {"sequence": "A" * 110, "mpnn_score": 1., "molecule_type": "VHH", "framework_valid": False}
    assert sequence_rules(row, [100, 150], set())["rejection_reasons"] == ["VHH_FRAMEWORK_INVALID"]

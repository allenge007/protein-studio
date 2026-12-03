import copy
from pathlib import Path
import tempfile

from src.science.scoring.protocol import make_protocol, PredictionCache


def protocol(**overrides):
    fields = dict(model="esmfold2", model_version="source-commit", weight_digest="weights-sha",
                  variant="full_msa", optimization_mode="off", target_scope="full_construct",
                  chains=[{"id": "A", "role": "target", "sequence": "ACD", "msa_digest": "msa-sha"},
                          {"id": "B", "role": "binder", "sequence": "DEF"}],
                  seed=42, parameters={"num_loops": 20, "num_diffusion_samples": 1},
                  numerical_mode={"fold": "float32", "esmc": "bfloat16"})
    fields.update(overrides)
    return make_protocol(**fields)


def test_protocol_reuses_aliases_but_separates_scientific_changes():
    base = protocol()
    renamed = [{"id": "target-new", "role": "target", "sequence": "ACD", "msa_digest": "msa-sha"},
               {"id": "binder-new", "role": "binder", "sequence": "DEF"}]
    assert protocol(chains=renamed)["cache_key"] == base["cache_key"]
    for changed in ({"seed": 43}, {"weight_digest": "new-weights"}, {"variant": "fast"},
                    {"optimization_mode": "fast"}, {"target_scope": "cropped"},
                    {"parameters": {"num_loops": 3, "num_diffusion_samples": 1}},
                    {"numerical_mode": {"fold": "bfloat16"}}, {"template_digest": "template"}):
        assert protocol(**changed)["cache_key"] != base["cache_key"]
    changed = copy.deepcopy(renamed)
    changed[0]["msa_digest"] = "different-msa"
    assert protocol(chains=changed)["cache_key"] != base["cache_key"]


def test_cache_never_reuses_missing_or_changed_scientific_artifacts():
    output = Path(__file__).resolve().parents[1] / "runs/infrastructure/scoring/validation"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as folder:
        run = Path(folder)
        structure = run / "structure.cif"
        structure.write_text("fixture-structure")
        cache = PredictionCache(run)
        cache.record(protocol(), prediction_id="first", artifacts=[structure], metadata={})
        assert cache.lookup(protocol())["prediction_id"] == "first"
        structure.write_text("changed")
        assert cache.lookup(protocol()) is None
        structure.unlink()
        assert cache.lookup(protocol()) is None

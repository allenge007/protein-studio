"""Content identities for scientific predictions, independent of task and file names."""
import hashlib
import json
from pathlib import Path

from src.core.utils import atomic_json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def msa_digest(path):
    """Headers can carry taxonomy used for pairing; retain them with all alignment rows."""
    return file_digest(path)


def make_protocol(*, model, model_version, weight_digest, variant, optimization_mode,
                  chains, target_scope, seed, parameters, numerical_mode, template_digest=None):
    # Chain order and sequence multiplicity are scientific inputs. Display IDs are not.
    inputs = [{"sequence": c["sequence"], "role": c["role"],
               "residue_positions": c.get("residue_positions"), "msa_digest": c.get("msa_digest")}
              for c in chains]
    protocol = {"schema_version": 1, "model": model, "model_version": model_version,
                "weight_digest": weight_digest, "variant": variant, "optimization_mode": optimization_mode,
                "chains": inputs, "target_scope": target_scope, "seed": seed,
                "parameters": parameters, "numerical_mode": numerical_mode, "template_digest": template_digest}
    protocol["input_digest"] = digest(inputs)
    protocol["cache_key"] = digest(protocol)
    return protocol


class PredictionCache:
    """Run-local reuse across T1/T2/final export; cached files remain auditable artifacts."""
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.root = self.run / "3_final_results/prediction_cache"

    def lookup(self, protocol):
        path = self.root / (protocol["cache_key"] + ".json")
        if not path.exists():
            return None
        record = json.loads(path.read_text())
        if record["protocol"] != protocol or record["status"] != "SUCCEEDED":
            return None
        for item in record["artifacts"]:
            artifact = self.run / item["path"]
            if not artifact.is_file() or file_digest(artifact) != item["sha256"]:
                return None
        return record

    def record(self, protocol, *, prediction_id, artifacts, metadata):
        files = []
        for path in artifacts:
            path = Path(path).resolve()
            files.append({"path": str(path.relative_to(self.run)), "sha256": file_digest(path)})
        record = {"status": "SUCCEEDED", "prediction_id": prediction_id, "protocol": protocol,
                  "artifacts": files, "metadata": metadata}
        atomic_json(self.root / (protocol["cache_key"] + ".json"), record)
        return record

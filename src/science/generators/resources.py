"""Use measured, comparable generator jobs as memory floors for later inputs."""
import hashlib
import json
import math
from pathlib import Path

import gemmi


def input_size(run, spec):
    paths = ([run / spec["target_pdb"]] if spec.get("target_pdb") else
             list((run / spec["pdb_directory"]).glob("*.pdb")))
    return max((sum(bool(residue.find_atom("CA", "*")) for chain in gemmi.read_structure(str(path))[0]
                    for residue in chain) for path in paths), default=0)


def comparable(spec):
    fields = ("adapter", "source_commit", "weights", "model_name", "mpnn_variant", "count",
              "framework_pdb", "design_loops", "diffusion_steps", "temperature", "batch_size")
    values = {key: spec.get(key) for key in fields}
    if spec.get("contig"):
        values["binder_contig"] = spec["contig"].split()[-1]
    return values


def memory_requirement(project, run, spec, configured_gb):
    size, samples = input_size(run, spec), []
    identity = comparable(spec)
    for path in (project / "runs").glob("*/*/*/2_subagent_tasks/S[23]-*/attempt_*/job_*/collected/artifacts/execution.json"):
        try:
            record = json.loads(path.read_text())
            previous = record.get("spec", {})
            peak = record.get("peak_job_memory_mb")
            if comparable(previous) != identity or record.get("source_commit") != spec["source_commit"] or not peak or not math.isfinite(peak):
                continue
            old_run = path.parents[6]
            samples.append({"input_residues": input_size(old_run, previous), "peak_job_memory_mb": peak,
                "evidence": str(path.relative_to(project)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        except (OSError, ValueError, KeyError):
            continue  # Only complete, readable execution records provide a floor.
    upper = min((sample["input_residues"] for sample in samples if sample["input_residues"] >= size), default=None)
    covered = [sample for sample in samples if upper is None or sample["input_residues"] <= upper]
    highest = max(covered, key=lambda sample: sample["peak_job_memory_mb"], default=None)
    minimum = max(configured_gb, math.ceil(highest["peak_job_memory_mb"] / 1024) if highest else 0)
    return {"input_residues": size, "configured_min_vram_gb": configured_gb, "min_vram_gb": minimum,
        "measured_floor": highest, "observed_input_upper_bound": upper, "comparable_samples": len(covered),
        "scope": "Observed NVML process-group peaks, not a guaranteed maximum. Same model/source/path and inference shape settings; never lowers configured memory or sharing margin."}

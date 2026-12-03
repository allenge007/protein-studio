"""Resolve the frozen ESMFold2 protocol inputs for evaluation-only control measurements.

A control window must cofold with exactly the scientific inputs a candidate batch uses:
the same weight digests, inference parameters, numerical mode, seed and target chains,
all read from the run's frozen ``effective_scientific_configs``. The candidate adapter
``src/scoring/jobs.prepare_job`` resolves the same inputs, but that function is edited
directly by production work (for example the triangle-memory recovery mode), so this
module keeps the control reading separate and additive instead of restructuring it.

The two readings are kept in agreement by tests, not by prose: ``tests/test_controls.py``
prepares a real T2 batch with ``prepare_job`` and compares the spec it records with what
these functions resolve for the same run and environment, and
``src/scoring/controls.verify_window`` refuses a window whose measured protocol differs
from the stored candidate protocol of a real prediction.
"""
import json
from pathlib import Path

import gemmi
import yaml

from src.core.config import effective_profile_config
from .protocol import digest, file_digest, msa_digest


# Frozen local evaluation protocol: one full_msa sample, target-only MSA, no templates.
FULL_TARGET_PROTOCOL = {"model": "esmfold2_full", "variant": "full_msa", "optimization_mode": "off",
                        "samples": 1, "target_msa": True, "binder_msa": False, "templates": False}


def device_partition(gpu_count, trunk_device=None):
    """Placement is an execution/cache identity, never a change to scientific inputs."""
    if gpu_count not in (1, 2, 3):
        raise ValueError("Reference inference supports one, two or three GPUs")
    if trunk_device is not None and trunk_device not in range(1, gpu_count):
        raise ValueError("Trunk device must be an assigned auxiliary GPU")
    if gpu_count == 3 and trunk_device != 2:
        raise ValueError("Three-GPU execution requires trunk_device=2")
    if gpu_count == 1:
        return None
    return {"mode": (f"reference_lm_pair_cuda1_trunk_cuda{trunk_device}_v2" if trunk_device is not None
                     else "reference_lm_pair_cuda1_v1"), "gpu_count": gpu_count}


def esmfold2_context(project, run, manifest, *, environment, fast, chunk_size=None, esmc_offload=False,
                     triangle_early_release=False, caller_release=False, gpu_count=1, trunk_device=None,
                     lm_pair_offload=False):
    """Weight digests, protocol parameters and seed of the frozen ESMFold2 adapter."""
    frozen = manifest["effective_scientific_configs"]
    recipe = frozen["configs/environments/esmfold2_native.yaml"]["content"]
    weight_lock = frozen["configs/environments/esmfold2_artifacts.json"]["content"]
    campaign = effective_profile_config(frozen, manifest["campaign"])
    if recipe["kernel_backend"] is not None:
        raise ValueError("This native adapter currently uses the reference kernel backend")
    policy = frozen["configs/scoring_funnel.yaml"]["content"]
    mapping = yaml.safe_load((project / "configs/local/executors.yaml").read_text())["environments"][environment]
    variant = "fast" if fast else "full_msa"
    model_name = "esmfold2_fast" if fast else "esmfold2_full"
    selected_weights = [a for a in weight_lock["artifacts"] if a["path"].startswith("biohub--ESMC-6B/")
                        or a["path"].endswith("/ccd.pkl")
                        or a["path"].startswith("biohub--ESMFold2-Fast/" if fast else "biohub--ESMFold2/")]
    weight_digest = digest({a["path"]: a["sha256"] for a in selected_weights})
    parameters = {k: v for k, v in recipe["inference"].items() if k != "chunk_size"}
    version = {"sources": recipe["sources"],
               "adapter_sha256": file_digest(Path(__file__).with_name("esmfold2_runner.py"))}
    numerical = {"precision": recipe["precision"], "kernel_backend": recipe["kernel_backend"],
                 "chunk_size": chunk_size if chunk_size is not None else recipe["inference"]["chunk_size"],
                 "torch": recipe["torch"]}
    partition = device_partition(gpu_count, trunk_device)
    if esmc_offload or gpu_count > 1:
        numerical["esmc_offload"] = True
    if partition:
        numerical["device_partition"] = partition
    if triangle_early_release:
        numerical["triangle_memory_mode"] = "stock_early_release_v1"
    if caller_release:
        if fast:
            raise ValueError("caller_release is only supported for full_msa")
        numerical["full_loop_release"] = "release_dead_caller_locals_v2"
    if lm_pair_offload:
        if fast or not caller_release:
            raise ValueError("CPU LM-pair storage requires Full caller_release")
        numerical["lm_pair_storage"] = "cpu_per_loop_v1"
    seed = policy["funnel_tiers"]["tier_1_fast_screen"]["seeds"][0] if fast else campaign["protocol"]["local_seed"]
    return {"campaign": campaign, "policy": policy, "recipe": recipe, "mapping": mapping,
            "variant": variant, "model_name": model_name, "weight_digest": weight_digest,
            "parameters": parameters, "version": version, "numerical": numerical, "seed": seed}


def target_chain_inputs(run, manifest, dossier, *, fast, epitope=None, inputs=None):
    """Target chains of the frozen campaign input, from the same dossier as S5."""
    campaign = effective_profile_config(manifest)
    full_target = json.loads((dossier / "target_input.json").read_text())
    target_chains = []
    if fast:
        structure = gemmi.read_structure(str(run / epitope["design_pdb"]))
        for chain in structure[0]:
            residues = [r for r in chain if r.het_flag == "A" and any(a.name == "CA" for a in r)]
            target_chains.append({"role": "target", "source_chain": chain.name,
                                  "sequence": "".join(gemmi.find_tabulated_residue(r.name).one_letter_code for r in residues),
                                  "residue_positions": [r.seqid.num for r in residues]})
    else:
        if any(campaign["protocol"].get(k) != v for k, v in FULL_TARGET_PROTOCOL.items()):
            raise ValueError("Unsupported campaign protocol; native ESMFold2 currently requires one full_msa sample, target-only MSA and no templates")
        for chain in full_target["chains"]:
            msa = dossier / chain["msa"]
            relative = str(msa.relative_to(run))
            if inputs is not None:
                inputs.append(relative)
            target_chains.append({"role": "target", "source_chain": chain["id"], "sequence": chain["sequence"],
                                  "residue_positions": list(range(full_target["residue_range"][0], full_target["residue_range"][1] + 1)),
                                  "msa": relative, "msa_digest": msa_digest(msa)})
    return target_chains

"""Prepare prediction batches from frozen campaign inputs and candidate lineage."""
import argparse
import json
import math
from pathlib import Path
import shutil
import uuid

import gemmi
import numpy as np
import pyarrow.parquet as pq
import yaml

from src.core.config import effective_profile_config
from src.core.utils import atomic_json, input_attempt
from src.science.target.context import dossier_directory
from .protocol import PredictionCache, digest, file_digest, make_protocol, msa_digest
from .esmfold2_protocol import device_partition


def crop_t1_target_chains(structure, epitope, *, trigger_residues=520, max_residues=380,
                          shell_radius_A=18.0, min_per_chain=24):
    """Crop oversized target design structures (>trigger_residues) around the epitope for T1 fast screening."""
    chains_data = []
    for chain in structure[0]:
        residues = [r for r in chain if r.het_flag == "A" and any(a.name == "CA" for a in r)]
        if residues:
            chains_data.append((chain.name, residues))

    def _entry(name, res):
        return {
            "role": "target",
            "source_chain": name,
            "sequence": "".join(gemmi.find_tabulated_residue(r.name).one_letter_code for r in res),
            "residue_positions": [r.seqid.num for r in res],
        }

    total = sum(len(res) for _, res in chains_data)
    short_protomer_multimer = bool(chains_data) and len(chains_data) > 1 and max(len(res) for _, res in chains_data) <= 220
    if total <= trigger_residues or short_protomer_multimer or not chains_data:
        return ([_entry(name, res) for name, res in chains_data],
                {"cropped": False, "original_residues": total, "cropped_residues": total})

    tool_chain = epitope.get("tool_chain")
    required = set(epitope.get("uniprot_residues") or []) | set(epitope.get("hotspots_uniprot") or [])
    chained_req = {ch: set(pos) for ch, pos in (epitope.get("hotspot_conditioning_chained") or {}).items()}
    ep_coords = []
    for name, res in chains_data:
        req = (required if name == tool_chain else set()) | chained_req.get(name, set())
        for r in res:
            if r.seqid.num in req:
                ca = r.find_atom("CA", "*")
                ep_coords.append([float(ca.pos.x), float(ca.pos.y), float(ca.pos.z)])
    if not ep_coords or not any(name == tool_chain for name, _ in chains_data):
        return ([_entry(name, res) for name, res in chains_data],
                {"cropped": False, "original_residues": total, "cropped_residues": total})

    ep_arr = np.asarray(ep_coords, dtype=np.float64)
    n_other = sum(1 for name, _ in chains_data if name != tool_chain)
    other_budget = max(min_per_chain, min(120, (max_residues - 200) // n_other)) if n_other else 0
    tool_budget = max(160, max_residues - other_budget * n_other)

    cropped_chains = []
    per_chain_counts = {}
    for name, res in chains_data:
        coords = np.asarray(
            [[float(r.find_atom("CA", "*").pos.x), float(r.find_atom("CA", "*").pos.y), float(r.find_atom("CA", "*").pos.z)]
             for r in res],
            dtype=np.float64,
        )
        dists = np.linalg.norm(coords[:, None, :] - ep_arr[None, :, :], axis=-1).min(axis=1)
        budget = min(len(res), tool_budget if name == tool_chain else other_budget)
        req_for_chain = (required if name == tool_chain else set()) | chained_req.get(name, set())
        req_idxs = [i for i, r in enumerate(res) if r.seqid.num in req_for_chain]
        if req_idxs:
            lo, hi = min(req_idxs), max(req_idxs)
            if hi - lo + 1 <= budget:
                while (hi - lo + 1) < budget and (lo > 0 or hi + 1 < len(res)):
                    left_d = dists[lo - 1] if lo > 0 else float("inf")
                    right_d = dists[hi + 1] if hi + 1 < len(res) else float("inf")
                    if left_d <= right_d and lo > 0:
                        lo -= 1
                    elif hi + 1 < len(res):
                        hi += 1
                    else:
                        lo -= 1
                indices = list(range(lo, hi + 1))
            else:
                kept = set(req_idxs)
                for i, d in enumerate(dists):
                    if d <= shell_radius_A:
                        for k in range(max(0, i - 2), min(len(res), i + 3)):
                            kept.add(k)
                if len(kept) > budget:
                    non_req = sorted((i for i in kept if i not in req_idxs), key=lambda i: (float(dists[i]), i))
                    kept = set(req_idxs) | set(non_req[:max(0, budget - len(req_idxs))])
                indices = sorted(kept)
        else:
            lo = hi = int(np.argmin(dists))
            while (hi - lo + 1) < budget and (lo > 0 or hi + 1 < len(res)):
                left_d = dists[lo - 1] if lo > 0 else float("inf")
                right_d = dists[hi + 1] if hi + 1 < len(res) else float("inf")
                if left_d <= right_d and lo > 0:
                    lo -= 1
                elif hi + 1 < len(res):
                    hi += 1
                else:
                    lo -= 1
            indices = list(range(lo, hi + 1))
        chosen = [res[i] for i in indices]
        cropped_chains.append(_entry(name, chosen))
        per_chain_counts[name] = len(chosen)

    cropped_total = sum(per_chain_counts.values())
    return (cropped_chains,
            {"cropped": True, "original_residues": total, "cropped_residues": cropped_total,
             "chains": per_chain_counts})


def measured_complex_peak_mb(task):
    """Highest complex-scale ESMFold2 peak recorded for this task, in MiB.

    The task keeps three kinds of measured evidence: the shared-fault signature,
    the current/last job's stdout, and observation history. Only successful
    prediction records and an explicit measured-peak list contribute; an absent
    measurement returns ``None`` instead of substituting the configured estimate.
    """
    peaks = []

    def remember(value):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
            peaks.append(float(value))

    fault = task.get("shared_fault") or {}
    for value in (fault.get("input_conditions") or {}).get("measured_peak_vram_mb") or []:
        remember(value)
    jobs = [task.get("job")] + list(task.get("job_history") or [])
    for job in jobs:
        if not isinstance(job, dict):
            continue
        observations = [job.get("last_observation")]
        observations.extend(entry.get("observation") for entry in job.get("reservation_history") or []
                            if isinstance(entry, dict))
        for observation in observations:
            if not isinstance(observation, dict):
                continue
            for key in ("stdout.log", "stdout"):
                text = observation.get(key)
                if not isinstance(text, str):
                    continue
                for line in text.splitlines():
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(record, dict) and record.get("status") == "SUCCEEDED":
                        remember(record.get("peak_vram_mb"))
    return max(peaks, default=None)


def recommended_full_memory_options(max_complex_aa: int) -> dict:
    """Choose deterministic ESMFold2 Full memory-saver options for <= 23 GiB GPUs."""
    total = int(max_complex_aa or 0)
    if total >= 1100:
        return {
            "esmc_offload": True,
            "caller_release": True,
            "triangle_early_release": True,
            "lm_pair_offload": True,
        }
    if total >= 550:
        return {
            "esmc_offload": True,
            "caller_release": True,
            "triangle_early_release": True,
            "lm_pair_offload": False,
        }
    return {
        "esmc_offload": False,
        "caller_release": False,
        "triangle_early_release": False,
        "lm_pair_offload": False,
    }


def prepare_job(project, run, task_id, *, esmc_offload=False, chunk_size=None, triangle_early_release=False,
                caller_release=False, gpu_count=1, trunk_device=None, lm_pair_offload=False,
                auto_memory_profile=False):
    directory = run / "2_subagent_tasks" / task_id
    task = json.loads((directory / "task_state.json").read_text())
    if task["stage"] == "S5" and task["tier"] == "T3":
        if esmc_offload or chunk_size is not None or triangle_early_release or caller_release or gpu_count != 1 or trunk_device is not None or lm_pair_offload:
            raise ValueError("ESM memory options apply only to T1/T2")
        from .crosscheck_jobs import prepare_crosscheck
        return prepare_crosscheck(project, run, task_id)
    if task["stage"] != "S5" or task["tier"] not in {"T1", "T2", "T2_STABILITY"}:
        raise ValueError("This adapter prepares ESMFold2 T1/T2/T2_STABILITY prediction batches")
    manifest = json.loads((run / "manifest.json").read_text())
    frozen = manifest["effective_scientific_configs"]
    recipe = frozen["configs/environments/esmfold2_native.yaml"]["content"]
    weight_lock = frozen["configs/environments/esmfold2_artifacts.json"]["content"]
    campaign = effective_profile_config(frozen, manifest["campaign"])
    if recipe["kernel_backend"] is not None:
        raise ValueError("This native adapter currently uses the reference kernel backend")
    policy = frozen["configs/scoring_funnel.yaml"]["content"]
    mapping = yaml.safe_load((project / "configs/local/executors.yaml").read_text())["environments"][task["environment"]]
    partition = device_partition(gpu_count, trunk_device)
    if gpu_count > 1:
        esmc_offload = True
    fast = task["tier"] == "T1"
    variant = "fast" if fast else "full_msa"
    model_name = "esmfold2_fast" if fast else "esmfold2_full"
    all_rows = pq.read_table(run / "3_final_results/candidate_metrics.parquet").to_pylist()
    candidates = {r["candidate_id"]: r for r in all_rows}
    first_dossier = None
    max_complex_aa = 0
    for cid in task["candidate_ids"]:
        cand = candidates[cid]
        dv = task["budget"].get("strategy_version", 1) if cand.get("binding_provenance") else cand.get("strategy_version", 1)
        ddir = dossier_directory(run, dv, manifest=manifest)
        if first_dossier is None:
            first_dossier = ddir
        if not fast:
            ft = json.loads((ddir / "target_input.json").read_text())
            t_aa = sum(len(c.get("sequence") or "") for c in ft.get("chains") or [])
            max_complex_aa = max(max_complex_aa, t_aa + len(cand.get("sequence") or ""))
    if auto_memory_profile and not fast:
        rec_mem = recommended_full_memory_options(max_complex_aa)
        esmc_offload = bool(esmc_offload or rec_mem["esmc_offload"])
        caller_release = bool(caller_release or rec_mem["caller_release"])
        triangle_early_release = bool(triangle_early_release or rec_mem["triangle_early_release"])
        lm_pair_offload = bool(lm_pair_offload or rec_mem["lm_pair_offload"])

    input_name = f"input_trunk_cuda{trunk_device}_{gpu_count}gpu" if trunk_device is not None else ("input_multi_gpu" if gpu_count > 1 else "input")
    if lm_pair_offload:
        if task["tier"] not in {"T2", "T2_STABILITY"} or not caller_release:
            raise ValueError("CPU LM-pair storage requires Full caller_release")
        input_name += "_cpu_pair"
    folder = directory / f"attempt_{input_attempt(task):02d}" / input_name
    folder.mkdir(parents=True, exist_ok=True)
    runner = folder / "esmfold2_runner.py"
    shutil.copyfile(Path(__file__).with_name("esmfold2_runner.py"), runner)
    selected_weights = [a for a in weight_lock["artifacts"] if a["path"].startswith("biohub--ESMC-6B/")
                        or a["path"].endswith("/ccd.pkl")
                        or a["path"].startswith("biohub--ESMFold2-Fast/" if fast else "biohub--ESMFold2/")]
    weight_digest = digest({a["path"]: a["sha256"] for a in selected_weights})
    parameters = {k: v for k, v in recipe["inference"].items() if k != "chunk_size"}
    version = {"sources": recipe["sources"], "adapter_sha256": file_digest(runner)}
    numerical = {"precision": recipe["precision"], "kernel_backend": recipe["kernel_backend"],
                 "chunk_size": chunk_size if chunk_size is not None else recipe["inference"]["chunk_size"],
                 "torch": recipe["torch"]}
    if esmc_offload:
        numerical["esmc_offload"] = True
    if triangle_early_release:
        numerical["triangle_memory_mode"] = "stock_early_release_v1"
    if caller_release:
        numerical["full_loop_release"] = "release_dead_caller_locals_v2"
    if lm_pair_offload:
        numerical["lm_pair_storage"] = "cpu_per_loop_v1"
    if partition:
        numerical["device_partition"] = partition
    inputs, pending, reused = [str(runner.relative_to(run))], [], []
    cache = PredictionCache(run)
    if task["tier"] == "T2_STABILITY":
        raw_seeds = (task.get("budget") or {}).get("stability_seeds") or []
        seeds = [int(s) for s in raw_seeds]
        if not seeds:
            raise ValueError("T2_STABILITY batch requires non-empty budget.stability_seeds")
    else:
        default_seed = policy["funnel_tiers"]["tier_1_fast_screen"]["seeds"][0] if fast else campaign["protocol"]["local_seed"]
        seeds = [int(default_seed)]
    for candidate_id in task["candidate_ids"]:
        candidate = candidates[candidate_id]
        dossier_version = task["budget"].get("strategy_version", 1) if candidate.get("binding_provenance") else candidate.get("strategy_version", 1)
        dossier = dossier_directory(run, dossier_version, manifest=manifest)
        epitopes = yaml.safe_load((dossier / "epitopes.yaml").read_text())["epitopes"]
        full_target = json.loads((dossier / "target_input.json").read_text())
        target_chains = []
        t1_crop_info = None
        if fast:
            epitope = next(e for e in epitopes if e["epitope_id"] == candidate["epitope_id"])
            structure = gemmi.read_structure(str(run / epitope["design_pdb"]))
            target_chains, t1_crop_info = crop_t1_target_chains(structure, epitope)
        else:
            supported = {"model": "esmfold2_full", "variant": "full_msa", "optimization_mode": "off",
                         "samples": 1, "target_msa": True, "binder_msa": False, "templates": False}
            if any(campaign["protocol"].get(k) != v for k, v in supported.items()):
                raise ValueError("Unsupported campaign protocol; native ESMFold2 currently requires one full_msa sample, target-only MSA and no templates")
            for chain in full_target["chains"]:
                msa = dossier / chain["msa"]
                relative = str(msa.relative_to(run))
                inputs.append(relative)
                target_chains.append({"role": "target", "source_chain": chain["id"], "sequence": chain["sequence"],
                                      "residue_positions": list(range(full_target["residue_range"][0], full_target["residue_range"][1] + 1)),
                                      "msa": relative, "msa_digest": msa_digest(msa)})
        for seed in seeds:
            for purpose in (["monomer", "cofold"] if fast else ["cofold"]):
                chains = ([] if purpose == "monomer" else target_chains) + [{"role": "binder", "sequence": candidate["sequence"]}]
                chains = [{**c, "id": chr(65 + i)} for i, c in enumerate(chains)]
                scope = "binder_only" if purpose == "monomer" else "design_crop" if fast else "campaign_full"
                protocol = make_protocol(model=model_name, model_version=version, weight_digest=weight_digest,
                                         variant=variant, optimization_mode="off", chains=chains, target_scope=scope,
                                         seed=seed, parameters=parameters, numerical_mode=numerical)
                prediction_id = str(uuid.uuid5(uuid.UUID(manifest["run_uid"]), candidate_id + ":" + protocol["cache_key"]))
                item = {"prediction_id": prediction_id, "candidate_id": candidate_id, "purpose": purpose,
                        "chains": chains, "protocol": protocol, "tier": task["tier"]}
                hit = cache.lookup(protocol)
                if hit:
                    reused.append({**item, "cached": hit})
                else:
                    pending.append(item)
    # Cluster GPUs top out at 24 GiB total (~23 GiB usable on RTX 3090, ~22.07 GiB usable on A10).
    # Keep reservations strictly <= 22.5 GiB for single-GPU jobs, route >= 1100 aa complexes
    # (TFR1) onto exclusive RTX 3090s (min_vram_gb=22.2), and cap offloaded 550-1099 aa jobs
    # (EGFR/TL1A/TNFA) at 20.0 GiB instead of inheriting legacy un-offloaded peaks.
    full_cofold = not fast and any(item["purpose"] == "cofold" for item in pending)
    pending_max_aa = max(
        (sum(len(c.get("sequence") or "") for c in (item.get("chains") or []))
         for item in pending if item.get("purpose") == "cofold"),
        default=max_complex_aa,
    )
    measured_peak = measured_complex_peak_mb(task) if full_cofold and gpu_count == 1 else None
    reservation_gb = float(mapping["min_vram_gb"])
    if fast and gpu_count == 1:
        t1_max_aa = max(
            (sum(len(c.get("sequence") or "") for c in (item.get("chains") or []))
             for item in pending if item.get("purpose") == "cofold"),
            default=0,
        )
        if 0 < t1_max_aa <= 360:
            reservation_gb = min(reservation_gb, 14.5)
        elif 0 < t1_max_aa <= 500:
            reservation_gb = min(reservation_gb, 16.0)
    elif full_cofold and gpu_count == 1:
        if pending_max_aa >= 1100:
            reservation_gb = (
                min(21.5, max(reservation_gb, 21.0))
                if lm_pair_offload
                else min(22.5, max(reservation_gb, 22.2))
            )
        elif esmc_offload:
            reservation_gb = min(max(reservation_gb, 18.5), 20.0)
        elif measured_peak is not None:
            reservation_gb = min(22.5, max(reservation_gb, math.ceil(measured_peak / 512) / 2))
    elif measured_peak is not None:
        reservation_gb = min(22.5, max(reservation_gb, math.ceil(measured_peak / 512) / 2))
    spec = {"variant": variant, "weights": mapping["weights"], "sources": recipe["sources"],
            "numerical_mode": recipe["precision"], "chunk_size": numerical["chunk_size"],
            "esmc_offload": esmc_offload,
            "triangle_early_release": triangle_early_release,
            "caller_release": caller_release,
            "gpu_count": gpu_count,
            "trunk_device": trunk_device,
            "lm_pair_offload": lm_pair_offload,
            **({"t1_crop": t1_crop_info} if t1_crop_info and t1_crop_info.get("cropped") else {}),
            "predictions": pending, "reused": reused}
    spec_file = folder / "scoring_spec.json"
    atomic_json(spec_file, spec)
    inputs.append(str(spec_file.relative_to(run)))
    job = {"key": task["key"], "environment": task["environment"],
           "argv": ["{python}", str(runner.relative_to(run)), str(spec_file.relative_to(run))],
           "inputs": list(dict.fromkeys(inputs)), "artifacts": ["execution.json", "outputs.tar.gz"],
           "min_vram_gb": reservation_gb}
    if gpu_count > 1:
        job["min_vram_gb_per_gpu"] = [mapping["min_vram_gb"]] * gpu_count
    if full_cofold:
        job["allow_shared"] = False
        if measured_peak is not None:
            job["reason"] = (f"Exclusive Full-complex reservation from recorded peak {measured_peak:.0f} MiB "
                             f"({reservation_gb:.1f} GiB); shared admission leaves no measured margin")
    atomic_json(folder / "job_request.json", job)
    return {"job_request": job, "cached_predictions": len(reused), "pending_predictions": len(pending)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--esmc-offload", action="store_true",
                        help="Move ESMC weights to CPU after CUDA embeddings; retain fold parameters")
    parser.add_argument("--chunk-size", type=int, help="Override execution chunk size and record it in the protocol")
    parser.add_argument("--triangle-early-release", action="store_true",
                        help="Release dead stock triangle intermediates during inference; record separate cache identity")
    parser.add_argument("--caller-release", action="store_true",
                        help="Free the Full path's dead per-loop caller locals before the trunk; record separate cache identity")
    parser.add_argument("--gpu-count", type=int, choices=(1, 2, 3), default=1,
                        help="Same-node device count; three GPUs requires --trunk-device 2")
    parser.add_argument("--trunk-device", type=int, choices=(1, 2),
                        help="Move pair-grid trunk blocks to this auxiliary GPU; separate numerical cache identity")
    parser.add_argument("--lm-pair-offload", action="store_true",
                        help="Store the immutable LM pair grid on CPU between loops; compute stays on CUDA")
    args = parser.parse_args()
    print(json.dumps(prepare_job(args.project.resolve(), args.run.resolve(), args.task_id,
                                 esmc_offload=args.esmc_offload, chunk_size=args.chunk_size,
                                 triangle_early_release=args.triangle_early_release,
                                 caller_release=args.caller_release, gpu_count=args.gpu_count,
                                 trunk_device=args.trunk_device, lm_pair_offload=args.lm_pair_offload), indent=2))

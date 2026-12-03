"""Pinned Protenix v2 crosscheck; capture actual atom/token mapping before CIF output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time


def normalize_confidence(full, atom_chains, atom_residues):
    """Canonical proteins only: derive residue labels from the actual feature atom order."""
    import numpy as np
    def array(value):
        return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    pae = array(full["token_pair_pae"])
    atoms = array(full["atom_to_token_idx"]).astype(int)
    asym = array(full["token_asym_id"]).astype(int)
    atom_plddt = array(full["atom_plddt"]) * 100
    if pae.shape != (len(asym), len(asym)) or len(atoms) != len(atom_chains) or len(atoms) != len(atom_residues):
        raise ValueError("Actual atom/token correspondence does not match confidence arrays")
    if len(atom_plddt) != len(atoms) or not np.isfinite(pae).all() or not np.isfinite(atom_plddt).all():
        raise ValueError("Protenix did not return complete finite confidence arrays")
    mapping, plddt, seen = [], [], set()
    for token in range(len(asym)):
        indices = np.flatnonzero(atoms == token)
        residues = {(str(atom_chains[i]), int(atom_residues[i])) for i in indices}
        if len(residues) != 1:
            raise ValueError("Protein token must correspond to exactly one actual chain/residue")
        chain, position = residues.pop()
        if (chain, position) in seen:
            raise ValueError("This protein-only adapter requires one token per residue")
        seen.add((chain, position))
        mapping.append({"token_index": token, "chain_id": chain, "residue_position": position, "asym_id": int(asym[token])})
        plddt.append(float(atom_plddt[indices].mean()))
    return pae, np.asarray(plddt), mapping


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    root = Path(spec["weights"])
    for relative, expected in spec["asset_digests"].items():
        value = hashlib.sha256()
        with (root / relative).open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                value.update(chunk)
        if value.hexdigest() != expected:
            raise ValueError("Protenix asset differs from the frozen protocol: " + relative)
    os.environ["PROTENIX_ROOT_DIR"] = str(root)
    os.environ["LAYERNORM_TYPE"] = "torch"
    import numpy as np
    import torch
    from importlib.metadata import version
    from runner import inference
    from runner.dumper import DataDumper

    if torch.__version__ != spec["torch"] or version("protenix") != spec["source"]["version"]:
        raise ValueError("Installed Protenix/Torch versions differ from the frozen recipe")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The assigned GPU must support the recorded BF16 recipe")
    output = Path("output")
    output.mkdir(exist_ok=True)
    expected = {p["prediction_id"]: p for p in spec["predictions"]}
    inputs = {}
    for identity, item in expected.items():
        sequences = []
        for chain in item["chains"]:
            protein = {"sequence": chain["sequence"], "count": 1, "id": [chain["id"]]}
            if chain["role"] == "target":
                protein["unpairedMsaPath"] = str(Path(chain["msa"]).resolve())
            sequences.append({"proteinChain": protein})
        path = output / (identity + ".json")
        path.write_text(json.dumps([{"name": identity, "sequences": sequences}]))
        inputs[identity] = path
    timings, records, effective = {}, [], {}
    original_predict, original_dump, original_main = inference.InferenceRunner.predict, DataDumper.dump, inference.main
    started = time.monotonic()

    def measured_predict(runner, data):
        identity = data["sample_name"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.monotonic()
        result = original_predict(runner, data)
        torch.cuda.synchronize()
        timings[identity] = {"inference_sec": time.monotonic() - before,
                             "peak_vram_mb": torch.cuda.max_memory_reserved() / 1024**2}
        return result

    def mapped_dump(dumper, dataset_name, pdb_id, seed, pred_dict, atom_array, entity_poly_type):
        if len(pred_dict["full_data"]) != 1:
            raise ValueError("This adapter records exactly one sample per prediction")
        item = expected[pdb_id]
        pae, plddt, mapping = normalize_confidence(pred_dict["full_data"][0], atom_array.chain_id, atom_array.res_id)
        if len(mapping) != sum(len(c["sequence"]) for c in item["chains"]):
            raise ValueError("Protenix omitted or added residues relative to the full protein input")
        target = output / pdb_id
        target.mkdir(exist_ok=True)
        confidence_path, map_path = target / "confidence.npz", target / "chain_token_map.json"
        np.savez_compressed(confidence_path, pae=pae, plddt=plddt)
        map_path.write_text(json.dumps(mapping, indent=2))
        original_dump(dumper, dataset_name, pdb_id, seed, pred_dict, atom_array, entity_poly_type)
        native = output / "native" / pdb_id / f"seed_{seed}" / "predictions"
        structure = native / (pdb_id + "_sample_0.cif")
        summary = json.loads((native / (pdb_id + "_summary_confidence_sample_0.json")).read_text())
        if not structure.is_file():
            raise ValueError("Native Protenix structure output is missing")
        records.append({"prediction_id": pdb_id, "candidate_id": item["candidate_id"], "purpose": "cofold",
                        "protocol": item["protocol"], "status": "SUCCEEDED", "plddt_scale": "0_100",
                        "plddt_aggregation": "mean of atom pLDDT within each actual protein token",
                        "ptm": summary["ptm"], "iptm": summary["iptm"], **timings[pdb_id],
                        "cold_start_sec": cold_start if not records else 0,
                        "memory_scope": "PyTorch allocator reserved memory, including shared loaded model",
                        "structure_path": str(structure), "pae_path": str(confidence_path), "chain_token_map": str(map_path)})

    def batched_main(configs):
        nonlocal cold_start
        effective.update(json.loads(json.dumps(configs.to_dict())))
        runner = inference.InferenceRunner(configs)
        torch.cuda.synchronize()
        cold_start = time.monotonic() - started
        for identity, path in inputs.items():
            # Official infer_predict resets the seed before each single-input dataloader iteration.
            # Reuse the loaded model while keeping featurization independent of earlier batch items.
            Path(runner.error_dir).mkdir(parents=True, exist_ok=True)
            configs.input_json_path = str(path)
            inference.infer_predict(runner, configs)
            errors = list(Path(runner.error_dir).glob("*.txt"))
            if errors or not any(r["prediction_id"] == identity for r in records):
                raise RuntimeError("Protenix did not complete " + identity + "; inspect native/ERR")

    cold_start = 0
    command = ["protenix2_runner", "--model_name", "protenix-v2", "--input_json_path", str(next(iter(inputs.values()))),
               "--dump_dir", str(output / "native"), "--load_checkpoint_dir", str(root / "checkpoint"),
               "--seeds", str(spec["seed"]), "--need_atom_confidence", "true", "--num_workers", "0"]
    params = {**spec["parameters"], **{k: v for k, v in spec["numerical_mode"].items() if k not in {"layernorm", "seed_scope"}}}
    for name, value in params.items():
        command.extend(["--" + name, str(value).lower() if isinstance(value, bool) else str(value)])
    previous_argv = sys.argv
    inference.InferenceRunner.predict, DataDumper.dump, inference.main = measured_predict, mapped_dump, batched_main
    try:
        sys.argv = command
        inference.run()
    finally:
        sys.argv = previous_argv
        inference.InferenceRunner.predict, DataDumper.dump, inference.main = original_predict, original_dump, original_main
    (output / "predictions.json").write_text(json.dumps(records, indent=2))
    (output / "effective_config.json").write_text(json.dumps(effective, indent=2))
    artifacts = sorted(p for p in output.rglob("*") if p.is_file())
    execution = {"adapter": "protenix2_native", "source": spec["source"], "python": sys.version,
                 "torch": torch.__version__, "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                 "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "command": command,
                 "asset_digests": spec["asset_digests"], "wall_time_sec": time.monotonic() - started,
                 "predictions": len(records), "artifacts": [{"path": str(p), "bytes": p.stat().st_size,
                 "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts]}
    Path("execution.json").write_text(json.dumps(execution, indent=2))
    with tarfile.open("outputs.tar.gz", "w:gz") as archive:
        for path in artifacts:
            archive.add(path, arcname=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    main(parser.parse_args().spec)

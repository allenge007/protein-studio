"""Standalone pinned Boltz-2 protein crosscheck with actual feature-to-PAE mapping."""
import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
import random
import tarfile
import time


def main(spec_path):
    import numpy as np
    import torch
    import yaml
    from boltz.main import cli
    from boltz.model.models.boltz2 import Boltz2
    from boltz.data.types import StructureV2

    spec = json.loads(Path(spec_path).read_text())
    if torch.__version__ != spec["torch"] or version("boltz") != spec["source"]["version"]:
        raise ValueError("Installed Torch/Boltz versions differ from the frozen prediction protocol")
    if not torch.cuda.is_available():
        raise RuntimeError("The assigned GPU cannot initialize CUDA")
    weights = Path(spec["weights"])
    for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar"):
        if not (weights / name).is_file():
            raise ValueError("Prepare locked Boltz assets before launching: " + name)
    output = Path("output")
    inputs = output / "boltz_inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    expected = {p["prediction_id"]: p for p in spec["predictions"]}
    for identity, prediction in expected.items():
        chains = []
        for chain in prediction["chains"]:
            if chain["role"] == "target" and not chain.get("msa"):
                raise ValueError("Crosscheck requires the recorded cached target MSA")
            chains.append({"protein": {"id": chain["id"], "sequence": chain["sequence"],
                                      "msa": str(Path(chain["msa"]).resolve()) if chain.get("msa") else "empty"}})
        (inputs / (identity + ".yaml")).write_text(yaml.safe_dump({"version": 1, "sequences": chains}, sort_keys=False))
    native = output / "native" / "boltz_results_boltz_inputs"
    timings, mappings, token_indices = {}, {}, {}
    original = Boltz2.predict_step
    started = time.monotonic()

    def measured_predict(model, batch, batch_idx, dataloader_idx=0):
        if len(batch["record"]) != 1:
            raise ValueError("This adapter records one protein complex per model batch")
        identity = batch["record"][0].id
        prediction = expected[identity]
        if identity in mappings:
            raise ValueError("Upstream repeated a record instead of delivering its assigned input")
        seed = prediction["protocol"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        structure = StructureV2.load(native / "processed/structures" / (identity + ".npz"))
        if not structure.mask.all():
            raise ValueError("Protein-only crosscheck cannot silently omit invalid chains")
        names = {int(c["asym_id"]): str(c["name"]) for c in structure.chains}
        indices = batch["token_pad_mask"][0].bool().nonzero().flatten().tolist()
        asym = batch["asym_id"][0].tolist()
        residues = batch["residue_index"][0].tolist()
        token_indices[identity] = indices
        mappings[identity] = [{"token_index": i, "model_token_index": source_index,
                               "chain_id": names[int(asym[source_index])], "asym_id": int(asym[source_index]),
                               "residue_position": int(residues[source_index]) + 1}
                              for i, source_index in enumerate(indices)]
        torch.cuda.synchronize()
        cold = time.monotonic() - started if not timings else 0
        torch.cuda.reset_peak_memory_stats()
        before = time.monotonic()
        result = original(model, batch, batch_idx, dataloader_idx)
        torch.cuda.synchronize()
        if result.get("exception"):
            raise RuntimeError("Boltz reported CUDA out of memory for " + identity)
        timings[identity] = {"cold_start_sec": cold, "inference_sec": time.monotonic() - before,
                             "peak_vram_mb": torch.cuda.max_memory_reserved() / 1024**2}
        return result

    Boltz2.predict_step = measured_predict
    params = spec["parameters"]
    command = ["predict", str(inputs), "--model", "boltz2", "--cache", str(weights),
               "--checkpoint", str(weights / "boltz2_conf.ckpt"), "--out_dir", str(output / "native"),
               "--devices", "1", "--accelerator", "gpu", "--num_workers", "0", "--no_kernels",
               "--write_full_pae", "--output_format", "mmcif", "--override", "--seed", str(spec["seed"])]
    for name, value in params.items():
        command.extend(["--" + name, str(value)])
    try:
        cli.main(command, standalone_mode=False)
    finally:
        Boltz2.predict_step = original
    records = []
    for identity, prediction in expected.items():
        folder = native / "predictions" / identity
        structure_file = folder / (identity + "_model_0.cif")
        confidence = json.loads((folder / ("confidence_" + identity + "_model_0.json")).read_text())
        indices = token_indices[identity]
        with np.load(folder / ("pae_" + identity + "_model_0.npz"), allow_pickle=False) as values:
            pae = values["pae"][np.ix_(indices, indices)]
        with np.load(folder / ("plddt_" + identity + "_model_0.npz"), allow_pickle=False) as values:
            plddt = values["plddt"][indices] * 100
        if not structure_file.is_file() or not np.isfinite(pae).all() or not np.isfinite(plddt).all():
            raise ValueError("Boltz did not deliver finite scientific outputs")
        normalized = output / identity
        normalized.mkdir(exist_ok=True)
        array_file, map_file = normalized / "confidence.npz", normalized / "chain_token_map.json"
        np.savez_compressed(array_file, pae=pae, plddt=plddt)
        map_file.write_text(json.dumps(mappings[identity], indent=2))
        records.append({"prediction_id": identity, "candidate_id": prediction["candidate_id"], "purpose": "cofold",
                        "protocol": prediction["protocol"], "status": "SUCCEEDED", "plddt_scale": "0_100",
                        "ptm": confidence["ptm"], "iptm": confidence["iptm"], **timings[identity],
                        "memory_scope": "PyTorch allocator reserved memory, including the shared loaded model",
                        "structure_path": str(structure_file), "pae_path": str(array_file), "chain_token_map": str(map_file)})
    (output / "predictions.json").write_text(json.dumps(records, indent=2))
    artifacts = sorted(p for p in output.rglob("*") if p.is_file())
    execution = {"adapter": "boltz2_native", "source": spec["source"], "torch": torch.__version__,
                 "cuda_build": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                 "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"], "command": command,
                 "wall_time_sec": time.monotonic() - started, "predictions": len(records),
                 "seed_scope": "reset Python/NumPy/PyTorch RNG per prediction; model loading shared within batch",
                 "artifacts": [{"path": str(p), "bytes": p.stat().st_size,
                                "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in artifacts]}
    Path("execution.json").write_text(json.dumps(execution, indent=2))
    with tarfile.open("outputs.tar.gz", "w:gz") as archive:
        for path in artifacts:
            archive.add(path, arcname=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    main(parser.parse_args().spec)

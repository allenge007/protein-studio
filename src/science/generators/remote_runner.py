"""Standalone scientific generator runner, executed by the selected remote Python."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
import time


def sequence_options(value):
    """Explicit sampling preferences; these do not guarantee sequence complexity."""
    allowed = {"amino_acid_bias", "omit_amino_acids", "rationale"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Sequence options accept amino_acid_bias, omit_amino_acids and rationale")
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    result = {}
    bias = value.get("amino_acid_bias", {})
    if not isinstance(bias, dict) or any(
        aa not in alphabet or len(aa) != 1 or isinstance(weight, bool)
        or not isinstance(weight, (int, float)) or not math.isfinite(weight)
        for aa, weight in bias.items()
    ):
        raise ValueError("Amino-acid bias must map canonical single-letter residues to finite numbers")
    if bias:
        result["amino_acid_bias"] = {aa: float(bias[aa]) for aa in sorted(bias)}
    omit = value.get("omit_amino_acids", "")
    if not isinstance(omit, str) or set(omit) - set(alphabet + "X") or set(alphabet) <= set(omit):
        raise ValueError("Omit residues must leave at least one canonical amino acid available")
    if omit:
        result["omit_amino_acids"] = "".join(aa for aa in alphabet + "X" if aa in omit or aa == "X")
    if "rationale" in value:
        if not isinstance(value["rationale"], str):
            raise ValueError("Sequence-option rationale must be text")
        result["rationale"] = value["rationale"]
    return result


def proteinmpnn_option_args(value, working):
    options = sequence_options(value)
    args, files = [], []
    if options.get("amino_acid_bias"):
        bias_file = working / "bias_AA.json"
        bias_file.write_text(json.dumps(options["amino_acid_bias"]) + "\n")
        args.extend(["--bias_AA_jsonl", str(bias_file)])
        files.append(bias_file)
    if options.get("omit_amino_acids"):
        args.extend(["--omit_AAs", options["omit_amino_acids"]])
    return args, files


def _require_gpu(backend: str, environment: dict) -> dict:
    """Configure backend memory allocators and verify CUDA availability without forced torch import."""
    if backend == "bindcraft2":
        environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        environment.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")
        existing_xla = environment.get("XLA_FLAGS", "").strip()
        if "--xla_gpu_enable_command_buffer=" not in existing_xla:
            environment["XLA_FLAGS"] = (existing_xla + " --xla_gpu_enable_command_buffer=").strip()
        os.environ["XLA_FLAGS"] = environment["XLA_FLAGS"]
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", environment["XLA_PYTHON_CLIENT_PREALLOCATE"])
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", environment["XLA_PYTHON_CLIENT_MEM_FRACTION"])
        import jax
        gpus = jax.devices("gpu")
        if not gpus:
            raise RuntimeError("The assigned GPU cannot initialize JAX CUDA")
        q = subprocess.run(
            ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        device_name = q.stdout.strip().splitlines()[0] if q.returncode == 0 and q.stdout.strip() else str(gpus[0])
        return {"framework": f"jax=={jax.__version__}", "cuda_build": None, "device": device_name}

    environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", environment["PYTORCH_CUDA_ALLOC_CONF"])
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The assigned GPU cannot initialize CUDA")
    return {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
    }


def main(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    backend = spec["adapter"]
    working = Path.cwd()
    output = working / "output"
    output.mkdir(exist_ok=True)
    source = Path(spec["source"])
    environment = dict(os.environ)
    gpu_info = _require_gpu(backend, environment)
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    environment["PYTHONPATH"] = os.pathsep.join([str(source / "src"), str(source), str(source / "include/SE3Transformer"), str(source / "env/SE3Transformer"), environment.get("PYTHONPATH", "")])
    commands, extra_files = [], []
    def execute(args, *, cwd=source):
        commands.append(args)
        subprocess.run(args, cwd=cwd, env=environment, check=True)
    run_cwd = source
    if backend in {"rfantibody", "rfdiffusion"}:
        prefix = output / "backbone"
        common = [f"inference.output_prefix={prefix}", f"inference.num_designs={spec['count']}",
                  f"inference.design_startnum={spec['seed']}", "inference.deterministic=True",
                  "inference.write_trajectory=False", f"inference.ckpt_override_path={spec['weights']}"]
        target = str((working / spec["target_pdb"]).resolve())
        hotspots = "ppi.hotspot_res=[" + ",".join(spec["hotspots"]) + "]"
        if backend == "rfantibody":
            command = [sys.executable, str(source / "scripts/rfdiffusion_inference.py"), "--config-name", "antibody", *common,
                       f"antibody.target_pdb={target}", f"antibody.framework_pdb={(working / spec['framework_pdb']).resolve()}",
                       "antibody.design_loops=[" + ",".join(spec["design_loops"]) + "]", hotspots,
                       f"diffuser.T={spec['diffusion_steps']}"]
        else:
            command = [sys.executable, str(source / "scripts/run_inference.py"), *common,
                       f"inference.input_pdb={target}", f"contigmap.contigs=[{spec['contig']}]", hotspots,
                       "denoiser.noise_scale_ca=0", "denoiser.noise_scale_frame=0"]
    elif backend in {"rfd4_proteina", "rfd4_proteina_partial"}:
        import yaml
        from atomworks.io.parser import parse
        from atomworks.io.utils.io_utils import to_cif_file

        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["WANDB_MODE"] = "disabled"

        def pdb_to_cif(pdb_path, cif_path):
            parsed_cif = parse(str(pdb_path), build_assembly=None)
            to_cif_file(parsed_cif["asym_unit"][0], str(cif_path))
            return cif_path

        if backend == "rfd4_proteina_partial":
            cplx_pdb = (working / spec["rfd4_complex_pdb"]).resolve()
            input_cifs = [str(pdb_to_cif(cplx_pdb, working / "rfd4_complex.cif"))]
        else:
            tgt_pdb = (working / spec["rfd4_target_pdb"]).resolve()
            input_cifs = [str(pdb_to_cif(tgt_pdb, working / "rfd4_target.cif"))]
            if spec.get("framework_pdb"):
                raw_fw = Path(spec["framework_pdb"])
                fw_pdb = raw_fw if raw_fw.is_absolute() else (working / raw_fw).resolve()
                input_cifs.append(str(pdb_to_cif(fw_pdb, working / "rfd4_framework.cif")))

        inputs_yaml = working / "rfd4_inputs.yaml"
        inputs_yaml.write_text(yaml.safe_dump({
            "backbone": {
                "input": input_cifs,
                "contig": spec["rfd4_contig"],
                "conditions": spec["rfd4_conditions"],
            }
        }, sort_keys=False))

        rfd4_out = working / "rfd4_out"
        rfd4_bin = str(Path(sys.executable).parent / "rfd4-generate")
        run_cwd = working
        command = [
            rfd4_bin,
            "inference_experiment=quickstart",
            f"hf_ckpt_path={spec['weights']}",
            "hf_ckpt_revision=null",
            f"inputs={inputs_yaml}",
            f"num_replicates={spec['count']}",
            f"batch_size={spec.get('batch_size', 1)}",
            f"seed={spec['seed']}",
            f"out_dir={rfd4_out}",
            f"recycle_strategy={spec.get('recycle_strategy', 'thinking_medium')}",
            "compile_lengths=null",
            f"num_workers={spec.get('num_workers', 0)}",
        ]
        if backend == "rfd4_proteina_partial":
            command.append(
                f"generation.args.partial_trajectory_fraction_steps={spec['partial_trajectory_fraction_steps']}"
            )
    elif backend in {"ppiflow", "ppiflow_partial"}:
        environment["WANDB_MODE"] = "disabled"
        environment["WANDB_DISABLED"] = "true"
        environment["PYTHONPATH"] = f"{source}{os.pathsep}{environment.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        ppiflow_out = working / "ppiflow_out"
        ppiflow_out.mkdir(parents=True, exist_ok=True)
        mode = spec["mode"]
        weight_path = str((Path(spec["weights"]) / spec["checkpoint_name"]).resolve())
        config_path = str((source / "configs" / spec["config_name"]).resolve())
        launcher = working / "run_ppiflow.py"
        launcher.write_text(
            '''import argparse
import importlib
from importlib.machinery import ModuleSpec
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint


def _make_pkg(name, search_locs=None):
    mod = ModuleType(name)
    mod.__spec__ = ModuleSpec(name, None, is_package=True)
    mod.__package__ = name
    mod.__path__ = list(search_locs or [])
    return mod


def _install_shims(src_root: Path):
    src_str = str(src_root)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    # Pure-PyTorch FusedLayerNorm avoiding nvcc / GLIBC>2.31 .so JIT build.
    if "models" not in sys.modules:
        sys.modules["models"] = _make_pkg("models", [str(src_root / "models")])

    class FusedLayerNorm(nn.LayerNorm):
        def kernel_forward(self, x):
            return self.forward(x)

    ln_mod = ModuleType("models.layer_norm.layer_norm")
    ln_mod.__spec__ = ModuleSpec("models.layer_norm.layer_norm", None)
    ln_mod.FusedLayerNorm = FusedLayerNorm
    ln_pkg = _make_pkg("models.layer_norm", [])
    ln_pkg.FusedLayerNorm = FusedLayerNorm
    ln_pkg.layer_norm = ln_mod
    sys.modules["models.layer_norm"] = ln_pkg
    sys.modules["models.layer_norm.layer_norm"] = ln_mod

    # Pure-PyTorch torch_scatter (data/utils.py only uses scatter_add).
    if importlib.util.find_spec("torch_scatter") is None:
        ts = _make_pkg("torch_scatter")

        def scatter_add(src, index, dim=-1, out=None, dim_size=None, fill_value=0):
            dim = dim % src.ndim if src.ndim else 0
            if out is None:
                size = list(src.shape)
                size[dim] = (
                    int(index.max().item()) + 1
                    if dim_size is None and index.numel()
                    else int(dim_size or 0)
                )
                out = src.new_full(size, fill_value)
            expand_shape = list(index.shape) + [1] * (src.ndim - index.ndim)
            idx = index.view(expand_shape).expand_as(src).long()
            return out.scatter_add(dim, idx, src)

        def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
            if reduce == "sum":
                return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)
            dim = dim % src.ndim if src.ndim else 0
            if out is None:
                size = list(src.shape)
                size[dim] = (
                    int(index.max().item()) + 1
                    if dim_size is None and index.numel()
                    else int(dim_size or 0)
                )
                out = src.new_zeros(size)
            expand_shape = list(index.shape) + [1] * (src.ndim - index.ndim)
            idx = index.view(expand_shape).expand_as(src).long()
            if reduce == "mean":
                return out.scatter_reduce(dim, idx, src, reduce="mean", include_self=False)
            if reduce in {"max", "amax"}:
                return out.scatter_reduce(dim, idx, src, reduce="amax", include_self=False)
            if reduce in {"min", "amin"}:
                return out.scatter_reduce(dim, idx, src, reduce="amin", include_self=False)
            return scatter_add(src, index, dim=dim, out=out, dim_size=dim_size)

        ts.scatter_add = scatter_add
        ts.scatter = scatter
        sys.modules["torch_scatter"] = ts

    # Core primitives imports deepspeed directly; EvoformerAttention stays disabled via config.
    if importlib.util.find_spec("deepspeed") is None:
        ds = _make_pkg("deepspeed")
        ds_ops = _make_pkg("deepspeed.ops")
        ds_comm_pkg = _make_pkg("deepspeed.comm")
        ds_comm = ModuleType("deepspeed.comm.comm")
        ds_comm.is_initialized = lambda: False
        ds_comm_pkg.comm = ds_comm
        ds_ckpt = ModuleType("deepspeed.checkpointing")
        ds_ckpt.is_configured = lambda: False
        ds_ckpt.checkpoint = torch.utils.checkpoint.checkpoint
        ds.ops = ds_ops
        ds.comm = ds_comm_pkg
        ds.checkpointing = ds_ckpt
        sys.modules["deepspeed"] = ds
        sys.modules["deepspeed.ops"] = ds_ops
        sys.modules["deepspeed.comm"] = ds_comm_pkg
        sys.modules["deepspeed.comm.comm"] = ds_comm
        sys.modules["deepspeed.checkpointing"] = ds_ckpt

    for opt_name in ("GPUtil", "protenix", "protenix.data", "protenix.data.kalign"):
        if opt_name not in sys.modules and importlib.util.find_spec(opt_name.split(".")[0]) is None:
            sys.modules[opt_name] = _make_pkg(opt_name)
    if hasattr(sys.modules.get("GPUtil"), "__spec__"):
        sys.modules["GPUtil"].getAvailable = lambda *a, **kw: [0]

    # Auxiliary CSV analysis libs are optional; S4-S6 re-compute all canonical interface metrics.
    stubbed_aux = []
    for aux_name in ("mdtraj", "freesasa", "tmtools"):
        if importlib.util.find_spec(aux_name) is None:
            sys.modules[aux_name] = _make_pkg(aux_name)
            stubbed_aux.append(aux_name)
    if stubbed_aux:
        if "tmtools" in stubbed_aux:
            sys.modules["tmtools"].tm_align = lambda *a, **kw: None
        import analysis.metrics as _am
        import analysis.antibody_metric as _abm
        _am.calc_mdtraj_metrics = lambda *a, **kw: {}
        _am.calc_other_metrics = lambda *a, **kw: {}
        _abm.calc_mdtraj_metrics = lambda *a, **kw: {}
        _abm.get_chain_sasa = lambda *a, **kw: 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-spec", required=True)
    run_spec = json.loads(Path(p.parse_args().run_spec).read_text())
    src_root = Path(run_spec["source_dir"])
    _install_shims(src_root)

    seed = int(run_spec["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        from lightning.pytorch import seed_everything
        seed_everything(seed, workers=True)
    except Exception:
        pass

    mode = run_spec["mode"]
    mod_name = {
        "binder": "sample_binder",
        "nanobody": "sample_antibody_nanobody",
        "binder_partial": "sample_binder_partial",
        "nanobody_partial": "sample_antibody_nanobody_partial",
    }[mode]
    pipe = importlib.import_module(mod_name)

    orig_update = pipe.ConfigManager.update_config
    def _safe_update(self, updates):
        cfg = orig_update(self, updates)
        cfg.setdefault("data", {}).setdefault("loader", {})["num_workers"] = 0
        cfg.setdefault("ppi_dataset", {})["samples_batch_size"] = 1
        exp = cfg.setdefault("experiment", {})
        exp["debug"] = True
        exp["num_devices"] = 1
        if "trainer" in exp and isinstance(exp["trainer"], dict):
            exp["trainer"]["strategy"] = "auto"
        return cfg
    pipe.ConfigManager.update_config = _safe_update

    sys.argv = [mod_name + ".py", *run_spec["cli_args"]]
    parser = pipe.get_parser()
    parsed = parser.parse_args()
    if hasattr(pipe, "validate_inputs"):
        pipe.validate_inputs(parsed)
    pipe.run_pipeline(parsed)


if __name__ == "__main__":
    main()
'''
        )
        if mode == "binder":
            cli_args = [
                "--input_pdb", str((working / spec["ppiflow_target_pdb"]).resolve()),
                "--target_chain", spec["ppiflow_target_chain"],
                "--config", config_path,
                "--specified_hotspots", spec["ppiflow_hotspots"],
                "--samples_min_length", str(spec["samples_min_length"]),
                "--samples_max_length", str(spec["samples_max_length"]),
                "--samples_per_target", str(spec["count"]),
                "--model_weights", weight_path,
                "--output_dir", str(ppiflow_out),
                "--name", "ppiflow_binder",
            ]
        elif mode == "nanobody":
            cli_args = [
                "--antigen_pdb", str((working / spec["ppiflow_target_pdb"]).resolve()),
                "--framework_pdb", str((working / spec["framework_pdb"]).resolve()),
                "--antigen_chain", spec["ppiflow_target_chain"],
                "--heavy_chain", spec["ppiflow_heavy_chain"],
                "--specified_hotspots", spec["ppiflow_hotspots"],
                "--cdr_length", spec["ppiflow_cdr_length"],
                "--samples_per_target", str(spec["count"]),
                "--config", config_path,
                "--model_weights", weight_path,
                "--output_dir", str(ppiflow_out),
                "--name", "ppiflow_vhh",
            ]
        elif mode == "binder_partial":
            cli_args = [
                "--input_pdb", str((working / spec["complex_pdb"]).resolve()),
                "--target_chain", spec["ppiflow_target_chain"],
                "--binder_chain", spec["ppiflow_binder_chain"],
                "--config", config_path,
                "--fixed_positions", spec["fixed_positions"],
                "--samples_per_target", str(spec["count"]),
                "--model_weights", weight_path,
                "--start_t", str(spec["start_t"]),
                "--output_dir", str(ppiflow_out),
                "--name", "ppiflow_binder_partial",
            ]
            if spec.get("ppiflow_hotspots"):
                cli_args.extend(["--specified_hotspots", spec["ppiflow_hotspots"]])
        elif mode == "nanobody_partial":
            cli_args = [
                "--complex_pdb", str((working / spec["complex_pdb"]).resolve()),
                "--antigen_chain", spec["ppiflow_target_chain"],
                "--heavy_chain", spec["ppiflow_binder_chain"],
                "--fixed_positions", spec["fixed_positions"],
                "--cdr_position", spec["cdr_position"],
                "--start_t", str(spec["start_t"]),
                "--samples_per_target", str(spec["count"]),
                "--retry_Limit", str(spec.get("retry_limit", 10)),
                "--config", config_path,
                "--model_weights", weight_path,
                "--output_dir", str(ppiflow_out),
                "--name", "ppiflow_vhh_partial",
            ]
            if spec.get("ppiflow_hotspots"):
                cli_args.extend(["--specified_hotspots", spec["ppiflow_hotspots"]])
        else:
            raise ValueError(f"Unsupported PPIFlow mode: {mode}")

        run_spec_path = working / "ppiflow_run_spec.json"
        run_spec_path.write_text(json.dumps({
            "source_dir": str(source),
            "mode": mode,
            "seed": spec.get("seed", 42),
            "cli_args": cli_args,
        }, indent=2))
        run_cwd = working
        command = [sys.executable, str(launcher), "--run-spec", str(run_spec_path)]
    elif backend == "bindcraft2":
        import copy as _copy
        import re as _re

        weights_path = Path(spec["weights"]).resolve()
        weights_root = weights_path.parent if weights_path.name == "alphafold" else weights_path
        card_slug = _re.sub(r"[^A-Za-z0-9]+", "_", str(gpu_info.get("device") or "gpu")).strip("_") or "gpu"
        compile_dir = weights_root / "compile_cache" / card_slug
        compile_dir.mkdir(parents=True, exist_ok=True)
        environment["BINDCRAFT_WEIGHTS"] = str(weights_root)
        environment["BINDCRAFT_AF2_PARAMS"] = str(weights_path)
        environment["JAX_COMPILATION_CACHE_DIR"] = str(compile_dir)
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["WANDB_MODE"] = "disabled"

        bc_out = working / "bindcraft_out"
        bc_out.mkdir(parents=True, exist_ok=True)
        campaign_cfg = _copy.deepcopy(spec["bindcraft2_campaign_config"])
        campaign_cfg["targets"][0]["target_path"] = str((working / spec["bindcraft2_target_pdb"]).resolve())
        campaign_cfg["project_folder"] = str(bc_out)
        campaign_json = working / "bindcraft_campaign.json"
        campaign_json.write_text(json.dumps(campaign_cfg, indent=2))
        run_cwd = source
        command = [str(Path(sys.executable).parent / "bindcraft"), "design", str(campaign_json)]
    elif backend == "proteinmpnn":
        parsed = working / "parsed.jsonl"
        execute([sys.executable, str(source / "helper_scripts/parse_multiple_chains.py"),
                 "--input_path", str((working / spec["pdb_directory"]).resolve()), "--output_path", str(parsed)])
        entries = [json.loads(line) for line in parsed.read_text().splitlines() if line.strip()]
        design_chains, fixed_positions = {}, {}
        for item in entries:
            definition = spec["backbones"][item["name"]]
            binder = definition["binder_chain"]
            chains = [k.removeprefix("seq_chain_") for k in item if k.startswith("seq_chain_")]
            design_chains[item["name"]] = [[binder], [c for c in chains if c != binder]]
            sequence = item["seq_chain_" + binder]
            positions = set(definition["design_positions"])
            if not positions or not positions.issubset(range(1, len(sequence) + 1)):
                raise ValueError("MPNN design mask is absent or outside the parsed binder chain")
            fixed_positions[item["name"]] = {c: ([] if c != binder else [p for p in range(1, len(sequence) + 1) if p not in positions]) for c in chains}
        chain_file, fixed_file = working / "chains.json", working / "fixed_positions.json"
        chain_file.write_text(json.dumps(design_chains))
        fixed_file.write_text(json.dumps(fixed_positions))
        command = [sys.executable, str(source / "protein_mpnn_run.py"), "--jsonl_path", str(parsed),
                   "--chain_id_jsonl", str(chain_file), "--fixed_positions_jsonl", str(fixed_file),
                   "--out_folder", str(output), "--num_seq_per_target", str(spec["count"]),
                   "--sampling_temp", str(spec["temperature"]), "--batch_size", str(spec.get("batch_size", 1)),
                   "--seed", str(spec["seed"]), "--path_to_model_weights", spec["weights"],
                   "--model_name", str(spec.get("model_name", "v_48_020")), "--save_score", "1"]
        option_args, extra_files = proteinmpnn_option_args(spec.get("sequence_options", {}), working)
        command.extend(option_args)
    else:
        raise ValueError("Unsupported generator: " + backend)
    peak, own_peak, stop = [0], [None], threading.Event()
    def sample_memory():
        while not stop.wait(.5):
            query = subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            if query.returncode == 0:
                peak[0] = max(peak[0], int(query.stdout.strip()))
            processes = subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            owned = []
            for line in processes.stdout.splitlines():
                try:
                    pid, memory = map(int, line.split(","))
                    if os.getpgid(pid) == os.getpgrp():
                        owned.append(memory)
                except (ValueError, ProcessLookupError):
                    continue
            if owned:
                own_peak[0] = max(own_peak[0] or 0, sum(owned))
    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    started = time.monotonic()
    try:
        execute(command, cwd=run_cwd)
    finally:
        stop.set()
        monitor.join()
    if backend in {"rfd4_proteina", "rfd4_proteina_partial"}:
        import shutil as _shutil
        generated = sorted((working / "rfd4_out").rglob("*_generated.cif"))
        for idx, src in enumerate(generated):
            _shutil.copy2(src, output / f"backbone_{idx}.cif")
    elif backend in {"ppiflow", "ppiflow_partial"}:
        import shutil as _shutil
        generated = sorted(
            p for p in (working / "ppiflow_out").glob("*.pdb")
            if p.is_file() and not p.name.endswith("_filtered.pdb")
        )
        for idx, src in enumerate(generated):
            _shutil.copy2(src, output / f"backbone_{idx:03d}.pdb")
    elif backend == "bindcraft2":
        import csv as _csv
        import shutil as _shutil

        bc_out = working / "bindcraft_out"
        max_collect = max(1, int(spec.get("count") or 1))
        collected_records = []
        seen_paths = set()
        seen_seqs = set()

        def _read_csv_rows(csv_path):
            if not csv_path.is_file():
                return []
            with csv_path.open(newline="") as fh:
                return list(_csv.DictReader(fh))

        def _float_or(val, default):
            try:
                return float(val) if val not in (None, "") else default
            except (TypeError, ValueError):
                return default

        def _try_add(cif_path, stage_name, row_meta=None):
            if len(collected_records) >= max_collect:
                return
            rp = cif_path.resolve()
            if not rp.is_file() or rp in seen_paths:
                return
            seq = (row_meta or {}).get("Binder_Sequence") or ""
            if seq and seq in seen_seqs:
                return
            seen_paths.add(rp)
            if seq:
                seen_seqs.add(seq)
            idx = len(collected_records)
            dst = output / f"backbone_{idx:03d}.cif"
            _shutil.copy2(rp, dst)
            collected_records.append({
                "output_file": dst.name,
                "source_stage": stage_name,
                "source_file": str(cif_path.relative_to(bc_out)) if cif_path.is_relative_to(bc_out) else cif_path.name,
                "design": (row_meta or {}).get("design"),
                "i_pTM": (row_meta or {}).get("i_pTM"),
                "i_pDAE": (row_meta or {}).get("i_pDAE"),
            })

        ranked_dir = bc_out / "3_Ranked"
        for row in _read_csv_rows(ranked_dir / "!_Ranked.csv"):
            d = row.get("design")
            if d:
                _try_add(ranked_dir / f"{d}.cif", "3_Ranked", row)
        for cif in sorted(ranked_dir.glob("*.cif")) if ranked_dir.is_dir() else ():
            _try_add(cif, "3_Ranked")

        refold_csv = _read_csv_rows(bc_out / "2_Refolded" / "!_Refolded.csv")
        refold_csv.sort(key=lambda r: (-_float_or(r.get("i_pTM"), -1.0), _float_or(r.get("i_pDAE"), 999.0)))
        complex_dir = bc_out / "2_Refolded" / "Complexes"
        for row in refold_csv:
            d = row.get("design")
            if d:
                _try_add(complex_dir / f"{d}.cif", "2_Refolded", row)
        for cif in sorted(complex_dir.glob("*.cif")) if complex_dir.is_dir() else ():
            _try_add(cif, "2_Refolded")

        traj_dir = bc_out / "1_Trajectories"
        traj_csv = _read_csv_rows(traj_dir / "!_Trajectories.csv")
        traj_csv.sort(key=lambda r: (-_float_or(r.get("i_pTM"), -1.0), _float_or(r.get("i_pDAE"), 999.0)))
        for row in traj_csv:
            d = row.get("design")
            if d and (traj_dir / d).is_dir():
                for cif in sorted((traj_dir / d).glob(f"{d}_trajectory*.cif")):
                    _try_add(cif, "1_Trajectories", row)
        for cif in sorted(traj_dir.rglob("*_trajectory*.cif")) if traj_dir.is_dir() else ():
            _try_add(cif, "1_Trajectories")

        if collected_records:
            (output / "bindcraft2_manifest.json").write_text(json.dumps(collected_records, indent=2))
    files = sorted(p for p in output.rglob("*") if p.is_file()) + extra_files
    expected = ".cif" if backend in {"rfd4_proteina", "rfd4_proteina_partial", "bindcraft2"} else (".pdb" if backend != "proteinmpnn" else ".fa")
    if not any(p.suffix == expected for p in files):
        raise RuntimeError("Generator exited without the required scientific artifacts")
    source_commit = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    metadata = {"adapter": backend, "source_commit": source_commit or spec.get("source_commit"), "spec": spec,
                "python": sys.version, **gpu_info,
                "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"],
                "wall_time_sec": time.monotonic() - started, "peak_device_memory_mb": peak[0],
                "peak_job_memory_mb": own_peak[0], "memory_scope": "NVML process memory summed over this job's process group; separate from whole-device usage",
                "timing_scope": "entire upstream process including cold model load; per-design TRB times retained",
                "commands": commands, "artifacts": [{"path": str(p.relative_to(working)),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size} for p in files]}
    (working / "execution.json").write_text(json.dumps(metadata, indent=2))
    with tarfile.open(working / "outputs.tar.gz", "w:gz") as archive:
        for file in files:
            archive.add(file, arcname=str(file.relative_to(working)))
        for name in ("parsed.jsonl", "chains.json", "fixed_positions.json"):
            if (working / name).exists():
                archive.add(working / name, arcname=name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    main(parser.parse_args().spec)

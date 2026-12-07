"""Real SSH cluster compute backend & dual-engine work generator for Flywheel v8."""
from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import tarfile
from typing import Any
import uuid

import gemmi
import numpy as np
import yaml

import src.compute.ssh_cluster as cm
from src.science.generators.local_cdr_evolve import (
    generate_round_variants,
    is_eligible_for_local_cdr_evolve,
    select_editable_cdr_sites,
)
from src.science.generators.rfd4 import (
    build_vhh_contig_and_layout,
    extract_cif_sequence_masks,
    map_hotspots_to_rfd4,
    prepare_rfd4_partial_complex,
    resolve_vhh_cdr_positions,
    resolve_vhh_framework_metadata,
    split_target_fragments,
    validate_partial_fraction,
)
from src.science.scoring.diagnostics import dequantize_pae_u8
from src.science.scoring.jobs import recommended_full_memory_options
from src.science.scoring.metrics import interface_confidence
from src.science.scoring.protocol import file_digest, make_protocol, msa_digest
from src.core.store import FlywheelStore

_AA20 = set("ACDEFGHIKLMNPQRSTVWY")
_VHH_FR1_PREFIXES = ("QVQL", "EVQL", "DVQL", "QITL", "QQQL")
_NGLYC_RE = re.compile(r"N[^P][ST]")


def parse_fasta_records(text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks).strip()))
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks).strip()))
    return records


def run_t0_checks(
    sequence: str,
    *,
    molecule_type: str,
    len_min: int,
    len_max: int,
    expected_fw_positions: list[int] | None = None,
    expected_fw_seq: str | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic zero-GPU T0 gate (length, alphabet, VHH motifs,Cys, framework lock, N-glyc)."""
    seq = sequence.strip().upper()
    reasons: list[str] = []
    if not (int(len_min) <= len(seq) <= int(len_max)):
        reasons.append(f"LENGTH_OUT_OF_RANGE:{len(seq)}")
    if not seq or set(seq) - _AA20:
        reasons.append("NON_CANONICAL_AA")
    if molecule_type.upper() == "VHH":
        if not seq.startswith(_VHH_FR1_PREFIXES):
            reasons.append("BAD_VHH_FR1")
        if not re.search(r"WG.G", seq[max(0, len(seq) - 16):]):
            reasons.append("BAD_VHH_FR4_WGG")
        if seq.count("C") < 2:
            reasons.append("LOW_CYS_COUNT")
        if expected_fw_positions and expected_fw_seq is not None:
            actual_fw = "".join(
                seq[p - 1] for p in expected_fw_positions if 1 <= p <= len(seq)
            )
            if actual_fw != expected_fw_seq:
                reasons.append("VHH_FRAMEWORK_MUTATED")
    if _NGLYC_RE.search(seq):
        reasons.append("NGLYC_MOTIF")
    return (len(reasons) == 0), reasons


def _load_pae_plddt_and_tokens(
    cif_path: Path,
    conf_path: Path,
    token_map_path: Path | None = None,
    target_chains_hint: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    with np.load(conf_path, allow_pickle=False) as d:
        if "pae_q" in d and "pae_step" in d:
            pae, plddt = dequantize_pae_u8(conf_path)
        else:
            pae = np.asarray(d["pae"], dtype=np.float32)
            plddt = np.asarray(d["plddt"], dtype=np.float32)

    if token_map_path and token_map_path.is_file():
        tokens = json.loads(token_map_path.read_text(encoding="utf-8"))
        chain_ids = []
        for t in tokens:
            cid = str(t["chain_id"])
            if cid not in chain_ids:
                chain_ids.append(cid)
    else:
        st = gemmi.read_structure(str(cif_path))
        tokens = []
        chain_ids = []
        idx = 0
        for ch in st[0]:
            res = [r for r in ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
            if not res:
                continue
            chain_ids.append(ch.name)
            for r in res:
                tokens.append({
                    "token_index": idx,
                    "chain_id": ch.name,
                    "residue_position": int(r.seqid.num),
                    "residue_name": r.name,
                })
                idx += 1

    if target_chains_hint:
        tset = set(target_chains_hint)
        chains = [{"id": cid, "role": "target" if cid in tset else "binder"} for cid in chain_ids]
    else:
        chains = [{"id": cid, "role": "binder" if cid == chain_ids[-1] else "target"} for cid in chain_ids]
    return pae, plddt, tokens, chains


def _esmfold2_weight_digest(project_root: Path, variant: str) -> tuple[str, dict[str, Any]]:
    recipe = yaml.safe_load((project_root / "configs/environments/esmfold2_native.yaml").read_text())
    wlock = json.loads((project_root / "configs/environments/esmfold2_artifacts.json").read_text())
    fast = variant == "fast"
    prefix = "biohub--ESMFold2-Fast/" if fast else "biohub--ESMFold2/"
    selected = [
        a for a in wlock["artifacts"]
        if a["path"].startswith("biohub--ESMC-6B/") or a["path"].endswith("/ccd.pkl") or a["path"].startswith(prefix)
    ]
    raw = json.dumps({a["path"]: a["sha256"] for a in selected}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest(), recipe


def make_official_esmfold2_digest_fn(project_root: Path, shared_root: Path):
    """Build a cached callback computing the exact official ESMFold2 cache_key for (target_id, seq, seed)."""
    project_root = Path(project_root).resolve()
    shared_root = Path(shared_root).resolve()
    runner_src = project_root / "src/science/scoring/esmfold2_runner.py"
    if not runner_src.is_file() or not (project_root / "configs/environments/esmfold2_native.yaml").is_file():
        return lambda _tid, _seq, _seed: "esmfold2_full_official_v1"

    weight_digest, recipe = _esmfold2_weight_digest(project_root, "full_msa")
    params = {k: v for k, v in recipe["inference"].items() if k != "chunk_size"}
    version = {"sources": recipe["sources"], "adapter_sha256": file_digest(runner_src)}
    target_cache: dict[str, list[dict[str, Any]] | None] = {}

    def _load_target_chains(tid: str) -> list[dict[str, Any]] | None:
        if tid in target_cache:
            return target_cache[tid]
        sdir = shared_root / tid
        tjson = sdir / "target_input.json"
        if not tjson.is_file():
            target_cache[tid] = None
            return None
        target_input = json.loads(tjson.read_text(encoding="utf-8"))
        r0, r1 = int(target_input["residue_range"][0]), int(target_input["residue_range"][1])
        tchains = []
        for ch in target_input["chains"]:
            msa_rel = str(ch["msa"])
            msa_src = sdir / msa_rel
            if not msa_src.is_file():
                target_cache[tid] = None
                return None
            tchains.append({
                "role": "target",
                "source_chain": ch["id"],
                "sequence": ch["sequence"],
                "residue_positions": list(range(r0, r1 + 1)),
                "msa": Path(msa_rel).name,
                "msa_digest": msa_digest(msa_src),
            })
        target_cache[tid] = tchains
        return tchains

    def _compute(tid: str, sequence: str, seed: int) -> str:
        tchains = _load_target_chains(tid)
        if not tchains:
            return "esmfold2_full_official_v1"
        seq = sequence.strip().upper()
        chains = tchains + [{"role": "binder", "sequence": seq}]
        chains = [{**c, "id": chr(65 + i)} for i, c in enumerate(chains)]
        max_aa = sum(len(c["sequence"]) for c in chains)
        mem_opts = recommended_full_memory_options(max_aa)
        numerical: dict[str, Any] = {
            "precision": recipe["precision"],
            "kernel_backend": recipe["kernel_backend"],
            "chunk_size": recipe["inference"]["chunk_size"],
            "torch": recipe["torch"],
        }
        if mem_opts["esmc_offload"]:
            numerical["esmc_offload"] = True
        if mem_opts["triangle_early_release"]:
            numerical["triangle_memory_mode"] = "stock_early_release_v1"
        if mem_opts["caller_release"]:
            numerical["full_loop_release"] = "release_dead_caller_locals_v2"
        if mem_opts["lm_pair_offload"]:
            numerical["lm_pair_storage"] = "cpu_per_loop_v1"
        p_seed = make_protocol(
            model="esmfold2_full",
            model_version=version,
            weight_digest=weight_digest,
            variant="full_msa",
            optimization_mode="off",
            chains=chains,
            target_scope="campaign_full",
            seed=int(seed),
            parameters=params,
            numerical_mode=numerical,
        )
        return str(p_seed["cache_key"])

    return _compute


def _upload_directory(cluster_cfg: dict[str, Any], host: str, local_dir: Path, remote_dir: str) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(local_dir.rglob("*")):
            if p.is_file():
                tar.add(p, arcname=str(p.relative_to(local_dir)), recursive=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    extract_code = (
        "import base64,io,sys,tarfile;"
        "data=base64.b64decode(sys.stdin.read().strip());"
        "tar=tarfile.open(fileobj=io.BytesIO(data),mode='r:gz');"
        "tar.extractall(sys.argv[1])"
    )
    script = (
        f"set -e\nmkdir -p {shlex.quote(remote_dir)}\n"
        f"python3 -c {shlex.quote(extract_code)} {shlex.quote(remote_dir)} <<'__FLYWHEEL_TAR__'\n"
        f"{b64}\n__FLYWHEEL_TAR__\n"
    )
    res = cm.ssh_run(cluster_cfg, host, script, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"SSH staging upload to {host}:{remote_dir} failed: {res.stderr.strip()[-500:]}")


class ClusterComputeBackend:
    """Real SSH GPU compute backend delegating to cluster_runtime + official runners."""

    def __init__(
        self,
        project_root: Path,
        store: FlywheelStore,
        *,
        cluster_cfg_path: Path | None = None,
        executors_cfg_path: Path | None = None,
        state_dir: Path | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.store = store
        self.cluster_cfg_path = cluster_cfg_path or (self.project_root / "configs/local/cluster.yaml")
        self.executors_cfg_path = executors_cfg_path or (self.project_root / "configs/local/executors.yaml")
        self.available = self.cluster_cfg_path.is_file() and self.executors_cfg_path.is_file()
        if self.available:
            self.cluster_cfg = cm.load_config(self.cluster_cfg_path)
            self.executors_cfg = yaml.safe_load(self.executors_cfg_path.read_text(encoding="utf-8")) or {}
            runtime_root = str((self.executors_cfg.get("remote") or {}).get("runtime_root") or "").rstrip("/")
            self.remote_jobs_base = f"{runtime_root}/runs/flywheel_v8" if runtime_root else "runs/flywheel_v8"
            self.monitor = cm.ClusterMonitor(
                self.cluster_cfg,
                output_dir=state_dir or (self.project_root / "runs/_flywheel/cluster_state"),
            )
            self.envs = self.executors_cfg.get("environments") or {}
        else:
            self.cluster_cfg = {}
            self.executors_cfg = {}
            self.remote_jobs_base = ""
            self.monitor = None
            self.envs = {}

    def _validated_envs_for(self, node_name: str, host: str) -> set[str]:
        out = set()
        for env_name, meta in self.envs.items():
            vnodes = set(meta.get("validated_nodes") or [])
            if node_name in vnodes or host in vnodes:
                out.add(env_name)
        return out

    def probe_gpus(self, *, persist: bool = True) -> list[dict[str, Any]]:
        if not self.available or self.monitor is None:
            return []
        if not persist and hasattr(self.monitor, "probe_readonly_nodes"):
            nodes = self.monitor.probe_readonly_nodes()
        else:
            try:
                ref_params = inspect.signature(self.monitor.refresh).parameters
                accepts_persist = ("persist" in ref_params) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in ref_params.values()
                )
            except (TypeError, ValueError):
                accepts_persist = False
            self.monitor.refresh(persist=persist) if accepts_persist else self.monitor.refresh()
            nodes = self.monitor.nodes
        sharing = (self.cluster_cfg.get("gpu_selection_policy") or {}).get("sharing", {})
        need_samples = int(sharing.get("trend_samples", 3))
        min_obs_sec = float(sharing.get("min_observation_sec", 20.0))
        max_util = float(sharing.get("max_util_pct", 20.0))

        gpus: list[dict[str, Any]] = []
        for node in nodes:
            if not node.reachable or node.error or node.shared_fs_mounted is False:
                continue
            v_envs = self._validated_envs_for(node.name, node.host)
            for g in node.gpus:
                if not re.fullmatch(r"GPU-[A-Za-z0-9-]+", g.uuid):
                    continue
                samples = g.recent_samples[-need_samples:]
                if g.status == "FREE":
                    samples_ok = True
                elif g.status == "PARTIAL":
                    samples_ok = (
                        len(samples) >= need_samples
                        and (samples[-1]["at"] - samples[0]["at"]) >= min_obs_sec
                        and all(float(s["util_pct"]) <= max_util for s in samples)
                    )
                else:
                    samples_ok = False
                avail_gb = round(max(0, g.free_vram_mb - g.reserved_vram_mb) / 1024.0, 2)
                gpus.append({
                    "node": node.name,
                    "host": node.host,
                    "gpu_index": int(g.index),
                    "gpu_uuid": g.uuid,
                    "gpu_name": g.name,
                    "status": g.status,
                    "free_vram_gb": avail_gb,
                    "total_vram_gb": round(g.total_vram_mb / 1024.0, 2),
                    "util_pct": float(g.util_pct),
                    "existing_reservations": int(g.reservation_count),
                    "recent_samples_ok": samples_ok,
                    "validated_envs": v_envs,
                })
        return gpus

    def _stage_rfd4_partial(
        self,
        job_id: str,
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_rfd4"])
        frac = validate_partial_fraction(float(payload.get("partial_fraction", 0.05)))
        parent_cif = Path(payload["parent_cif"])
        if not parent_cif.is_absolute():
            parent_cif = self.project_root / parent_cif
        prep = prepare_rfd4_partial_complex(
            parent_cif,
            stage_dir / "rfd4_complex.pdb",
            molecule_type=str(payload.get("molecule_type", "VHH")),
        )
        shutil.copyfile(self.project_root / "src/science/generators/remote_runner.py", stage_dir / "generator_runner.py")
        spec = {
            "adapter": "rfd4_proteina_partial",
            "source": env_meta.get("source", ""),
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "seed": int(payload.get("seed", 42)),
            "count": int(payload.get("count", 2)),
            "batch_size": 1,
            "num_workers": 0,
            "recycle_strategy": str(payload.get("recycle_strategy", "thinking_medium")),
            "partial_trajectory_fraction_steps": frac,
            "rfd4_complex_pdb": "rfd4_complex.pdb",
            "rfd4_contig": prep["rfd4_contig"],
            "rfd4_conditions": prep["rfd4_conditions"],
            "rfd4_target_map": prep["rfd4_target_map"],
            "binder_chain": prep["binder_chain"],
            "design_positions": prep["design_positions"],
            "framework_positions": prep["framework_positions"],
            "vhh_design": prep["vhh_design"],
        }
        (stage_dir / "generator_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} generator_runner.py generator_spec.json"
        meta = {
            "rfd4_target_map": prep["rfd4_target_map"],
            "binder_chain": prep["binder_chain"],
            "design_positions": prep["design_positions"],
            "framework_positions": prep["framework_positions"],
            "vhh_design": prep["vhh_design"],
        }
        return cmd, meta

    def _extract_target_pdb_for_denovo(
        self,
        target_id: str,
        t_row: dict[str, Any],
        payload: dict[str, Any],
        out_pdb: Path,
        *,
        max_target_residues: int = 720,
    ) -> Path:
        """Resolve or extract a clean target-only PDB (with canonical chain IDs & UniProt numbering) for RFD4 De Novo."""
        explicit = payload.get("target_pdb")
        if explicit:
            p = Path(explicit)
            if not p.is_absolute():
                p = self.project_root / p
            if p.is_file():
                shutil.copy2(p, out_pdb)
                return out_pdb

        shared_dir = Path(t_row["shared_dir"])
        if not shared_dir.is_absolute():
            shared_dir = self.project_root / shared_dir
        for cand_name in ("target_prepared.pdb", "target.pdb", "target.cif"):
            cand_p = shared_dir / cand_name
            if cand_p.is_file():
                st = gemmi.read_structure(str(cand_p))
                st.write_pdb(str(out_pdb))
                return out_pdb

        # Extract canonical target chains from the best available folded complex CIF on disk
        c_rows = self.store.query_all(
            """
            SELECT c.cif_relpath FROM candidates c
            LEFT JOIN predictions p ON c.candidate_id = p.candidate_id
            WHERE c.target_id=? AND c.cif_relpath IS NOT NULL AND c.cif_relpath != ''
            GROUP BY c.candidate_id
            ORDER BY MAX(COALESCE(p.ipsae_min, 0.0)) DESC, c.candidate_id ASC
            LIMIT 20
            """,
            (target_id,),
        )
        cif_path: Path | None = None
        for r in c_rows:
            raw_p = Path(str(r["cif_relpath"]))
            cand_p = raw_p if raw_p.is_absolute() else (self.project_root / raw_p)
            if cand_p.is_file():
                cif_path = cand_p
                break
        if cif_path is None:
            raise FileNotFoundError(
                f"No target PDB or folded complex CIF available on disk for RFD4 De Novo target {target_id}"
            )

        target_input_path = shared_dir / "target_input.json"
        declared_chains: list[dict[str, Any]] = []
        r0 = 1
        r1 = 0
        if target_input_path.is_file():
            ti = json.loads(target_input_path.read_text(encoding="utf-8"))
            declared_chains = list(ti.get("chains") or [])
            rr = ti.get("residue_range") or [1, 0]
            if len(rr) == 2:
                r0, r1 = int(rr[0]), int(rr[1])

        st = gemmi.read_structure(str(cif_path))
        model = st[0]
        poly_chains = [
            (ch, [r for r in ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None])
            for ch in model
        ]
        poly_chains = [(ch, rs) for ch, rs in poly_chains if rs]
        if len(poly_chains) < 2:
            raise ValueError(f"Complex CIF {cif_path} has fewer than 2 polymer chains")

        n_target = len(declared_chains) if (declared_chains and len(declared_chains) < len(poly_chains)) else (len(poly_chains) - 1)
        target_entries = poly_chains[:n_target]

        # Enforce max_target_residues (720 aa default for RFD4 on 24GB GPUs): for large homomers
        # such as TFR1 (2x672=1344 aa), keep the first protomer(s) that fit within budget.
        keep_all = bool(payload.get("keep_all_chains", False))
        max_chains_req = payload.get("max_target_chains")
        selected_entries: list[tuple[int, gemmi.Chain, list[gemmi.Residue]]] = []
        total_res = 0
        for idx, (ch, rs) in enumerate(target_entries):
            if max_chains_req is not None and len(selected_entries) >= max(1, int(max_chains_req)):
                break
            if not keep_all and selected_entries and (total_res + len(rs)) > max_target_residues:
                break
            selected_entries.append((idx, ch, rs))
            total_res += len(rs)

        out_st = gemmi.Structure()
        out_model = out_st.add_model(gemmi.Model(1))
        expected_span = (r1 - r0 + 1) if (r1 >= r0 and r0 >= 1) else 0
        for idx, ch, rs in selected_entries:
            src_cid = str(declared_chains[idx]["id"]) if idx < len(declared_chains) else ch.name
            new_ch = out_model.add_chain(gemmi.Chain(src_cid))
            use_uniprot = expected_span > 0 and len(rs) == expected_span
            for i0, res in enumerate(rs):
                rc = res.clone()
                rc.seqid = gemmi.SeqId((r0 + i0) if use_uniprot else (i0 + 1), " ")
                new_ch.add_residue(rc)

        out_pdb.parent.mkdir(parents=True, exist_ok=True)
        out_st.write_pdb(str(out_pdb))
        return out_pdb

    @staticmethod
    def _map_hotspots_best_effort(hotspots: list[str], target_map: list[dict[str, Any]]) -> list[str]:
        """Map declared hotspots onto RFD4 fragment selectors, tolerating 1-based fallback & dropped homomer chains."""
        if not hotspots:
            return []
        try:
            return map_hotspots_to_rfd4(hotspots, target_map)
        except ValueError:
            pass
        by_src = {(str(r["source_chain"]), int(r["source_res_id"])): f"{r['rfd4_chain']}/{r['rfd4_res_id']}" for r in target_map}
        by_rfd4 = {(str(r["rfd4_chain"]), int(r["source_res_id"])): f"{r['rfd4_chain']}/{r['rfd4_res_id']}" for r in target_map}
        by_local = {(str(r["source_chain"]), int(r["rfd4_res_id"])): f"{r['rfd4_chain']}/{r['rfd4_res_id']}" for r in target_map}
        mapped: list[str] = []
        for item in hotspots:
            m = re.match(r"^([A-Za-z]+)(-?\d+)$", str(item).strip())
            if not m:
                continue
            key = (m[1], int(m[2]))
            sel = by_src.get(key) or by_rfd4.get(key) or by_local.get(key)
            if sel and sel not in mapped:
                mapped.append(sel)
        return mapped

    def _stage_rfd4_denovo(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_rfd4"])
        target_id = str(job["target_id"])
        t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        mol_type = str(payload.get("molecule_type") or t_row["molecule_type"] or "VHH")
        is_vhh = mol_type.upper() == "VHH"

        raw_target_pdb = self._extract_target_pdb_for_denovo(
            target_id,
            t_row,
            payload,
            stage_dir / "source_target.pdb",
            max_target_residues=int(payload.get("max_target_residues", 720)),
        )
        fragments, target_map = split_target_fragments(
            raw_target_pdb,
            stage_dir / "rfd4_target.pdb",
            exclude_chains={"H"} if is_vhh else None,
        )
        raw_target_pdb.unlink(missing_ok=True)

        mapped_hotspots = self._map_hotspots_best_effort(list(payload.get("hotspots") or []), target_map)
        sel_target = [{"select": f"sel('{f['rfd4_chain']}/*/*/[N,CA,C,O]') and not has_nan_coord()"} for f in fragments]
        seq_target = ",".join(f["rfd4_chain"] for f in fragments)
        conditions: dict[str, Any] = {
            "C_CRDGRP": {"1": sel_target},
            "C_SEQ": {"true": [{"select": f"sel('{seq_target}')"}]},
        }
        if mapped_hotspots:
            conditions["C_HOT"] = {"true": [{"select": f"sel('{','.join(mapped_hotspots)}')"}]}

        shutil.copyfile(self.project_root / "src/science/generators/remote_runner.py", stage_dir / "generator_runner.py")
        spec: dict[str, Any] = {
            "adapter": "rfd4_proteina",
            "source": env_meta.get("source", ""),
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "seed": int(payload.get("seed", 42)),
            "count": int(payload.get("count", 4)),
            "batch_size": 1,
            "num_workers": 0,
            "recycle_strategy": str(payload.get("recycle_strategy", "thinking_medium")),
            "rfd4_target_pdb": "rfd4_target.pdb",
            "rfd4_target_map": target_map,
            "hotspots": mapped_hotspots,
        }

        vhh_design: dict[str, Any] | None = None
        binder_chain: str | None = None
        design_positions: list[int] | None = None
        framework_positions: list[int] = []

        if is_vhh:
            fw_req = str(payload.get("framework") or "h-NbBCII10.pdb")
            fw_dir = self.project_root / "configs/frameworks/vhh"
            fw_src = Path(fw_req)
            if not fw_src.is_file():
                fw_src = fw_dir / Path(fw_req).name
            if not fw_src.is_file():
                fw_src = fw_dir / "h-NbBCII10.pdb"
            if not fw_src.is_file():
                raise FileNotFoundError(f"VHH framework PDB not found: {fw_req}")
            shutil.copy2(fw_src, stage_dir / fw_src.name)
            fw_meta = resolve_vhh_framework_metadata(str(fw_src))
            loops = list(payload.get("design_loops") or ["H1:7", "H2:6", "H3:12"])
            contig, vhh_design = build_vhh_contig_and_layout(fragments, loops, fw_meta)
            fw_ch = str(fw_meta["framework_chain"])
            conditions["C_CRDGRP"]["2"] = [{"select": f"sel('{fw_ch}/*/*/[N,CA,C,O]') and not has_nan_coord()"}]
            conditions["C_SEQ"]["true"] = [{"select": f"sel('{seq_target},{fw_ch}')"}]
            binder_chain = fw_ch
            design_positions = vhh_design.get("design_positions")
            framework_positions = list(vhh_design.get("framework_positions") or [])
            spec.update(
                framework_pdb=fw_src.name,
                design_loops=loops,
                vhh_design=vhh_design,
                binder_chain=binder_chain,
                design_positions=design_positions,
                framework_positions=framework_positions,
            )
        else:
            len_min = int(t_row.get("len_min") or 40)
            len_max = int(t_row.get("len_max") or 100)
            req_len = int(payload.get("binder_length") or 60)
            binder_len = max(len_min, min(len_max, req_len))
            target_prefix = ",/0,".join(f"{f['rfd4_chain']}1-{f['length']}" for f in fragments)
            contig = f"{target_prefix},/0,{binder_len}-{binder_len}"
            spec.update(
                binder_length=binder_len,
                vhh_design=None,
                binder_chain=None,
                design_positions=None,
                framework_positions=[],
            )

        spec["rfd4_contig"] = contig
        spec["rfd4_conditions"] = conditions
        (stage_dir / "generator_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} generator_runner.py generator_spec.json"
        meta = {
            "rfd4_target_map": target_map,
            "target_rfd4_chains": [f["rfd4_chain"] for f in fragments],
            "binder_chain": binder_chain,
            "design_positions": design_positions,
            "framework_positions": framework_positions,
            "vhh_design": vhh_design,
            "mapped_hotspots": mapped_hotspots,
        }
        return cmd, meta

    def _stage_proteinmpnn(
        self,
        job_id: str,
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_proteinmpnn"])
        shutil.copyfile(self.project_root / "src/science/generators/remote_runner.py", stage_dir / "generator_runner.py")
        pdb_dir = stage_dir / "pdbs"
        pdb_dir.mkdir(parents=True, exist_ok=True)
        backbones_spec: dict[str, Any] = {}
        for item in payload["backbones"]:
            src_pdb = Path(item["pdb_path"])
            shutil.copy2(src_pdb, pdb_dir / src_pdb.name)
            backbones_spec[src_pdb.stem] = {
                "binder_chain": item["binder_chain"],
                "design_positions": [int(p) for p in item["design_positions"]],
            }
        spec = {
            "adapter": "proteinmpnn",
            "source": env_meta.get("source", ""),
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "model_name": str(payload.get("model_name", "v_48_020")),
            "pdb_directory": "pdbs",
            "backbones": backbones_spec,
            "count": int(payload.get("mpnn_count", 4)),
            "temperature": float(payload.get("temperature", 0.15)),
            "batch_size": 1,
            "seed": int(payload.get("seed", 42)),
            "sequence_options": {"omit_amino_acids": "CX"},
        }
        (stage_dir / "generator_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} generator_runner.py generator_spec.json"
        return cmd, {}

    def _stage_esmfold2(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_esmfold2_full"])
        target_id = str(job["target_id"])
        t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        shared_dir = Path(t_row["shared_dir"])
        target_input = json.loads((shared_dir / "target_input.json").read_text(encoding="utf-8"))

        runner_dst = stage_dir / "esmfold2_runner.py"
        shutil.copyfile(self.project_root / "src/science/scoring/esmfold2_runner.py", runner_dst)
        target_chains = []
        r0, r1 = int(target_input["residue_range"][0]), int(target_input["residue_range"][1])
        for ch in target_input["chains"]:
            msa_rel = str(ch["msa"])
            msa_src = shared_dir / msa_rel
            msa_dst = stage_dir / Path(msa_rel).name
            shutil.copy2(msa_src, msa_dst)
            target_chains.append({
                "role": "target",
                "source_chain": ch["id"],
                "sequence": ch["sequence"],
                "residue_positions": list(range(r0, r1 + 1)),
                "msa": msa_dst.name,
                "msa_digest": msa_digest(msa_dst),
            })

        weight_digest, recipe = _esmfold2_weight_digest(self.project_root, "full_msa")
        params = {k: v for k, v in recipe["inference"].items() if k != "chunk_size"}
        version = {"sources": recipe["sources"], "adapter_sha256": file_digest(runner_dst)}

        # Resolve candidate items (either dicts or IDs, or explicit candidate_ids for 5-seed stability)
        raw_cands = list(payload.get("candidates") or [])
        cand_items = []
        for item in raw_cands:
            if isinstance(item, dict):
                cand_items.append(item)
            elif isinstance(item, str) and item:
                rows = self.store.query_all("SELECT * FROM candidates WHERE candidate_id=?", (item,))
                if rows:
                    row = rows[0]
                    cand_items.append({"candidate_id": item, "sequence": row["sequence"], "parent_backbone_id": row["parent_backbone_id"], "parent_cid": row["parent_cid"]})
        if not cand_items:
            for cid in payload.get("candidate_ids", []):
                rows = self.store.query_all("SELECT * FROM candidates WHERE candidate_id=?", (cid,))
                if rows:
                    row = rows[0]
                    cand_items.append({"candidate_id": cid, "sequence": row["sequence"], "parent_backbone_id": row["parent_backbone_id"], "parent_cid": row["parent_cid"]})

        seeds = [int(s) for s in (payload.get("seeds") or [42])]
        max_aa = max(
            sum(len(c["sequence"]) for c in target_chains) + len(ci["sequence"])
            for ci in cand_items
        ) if cand_items else 400
        mem_opts = recommended_full_memory_options(max_aa)
        numerical = {
            "precision": recipe["precision"],
            "kernel_backend": recipe["kernel_backend"],
            "chunk_size": recipe["inference"]["chunk_size"],
            "torch": recipe["torch"],
        }
        if mem_opts["esmc_offload"]:
            numerical["esmc_offload"] = True
        if mem_opts["triangle_early_release"]:
            numerical["triangle_memory_mode"] = "stock_early_release_v1"
        if mem_opts["caller_release"]:
            numerical["full_loop_release"] = "release_dead_caller_locals_v2"
        if mem_opts["lm_pair_offload"]:
            numerical["lm_pair_storage"] = "cpu_per_loop_v1"

        predictions = []
        pred_meta: dict[str, Any] = {}
        for ci in cand_items:
            seq = str(ci["sequence"]).strip().upper()
            chains = target_chains + [{"role": "binder", "sequence": seq}]
            chains = [{**c, "id": chr(65 + i)} for i, c in enumerate(chains)]
            for seed in seeds:
                p_seed = make_protocol(
                    model="esmfold2_full",
                    model_version=version,
                    weight_digest=weight_digest,
                    variant="full_msa",
                    optimization_mode="off",
                    chains=chains,
                    target_scope="campaign_full",
                    seed=seed,
                    parameters=params,
                    numerical_mode=numerical,
                )
                cached = self.store.lookup_cached_prediction(target_id, seq, p_seed["cache_key"], seed)
                if cached is not None:
                    continue
                pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{target_id}:{ci['candidate_id']}:{p_seed['cache_key']}:{seed}"))
                predictions.append({
                    "prediction_id": pid,
                    "candidate_id": ci["candidate_id"],
                    "purpose": "cofold",
                    "chains": chains,
                    "protocol": p_seed,
                    "tier": "T2_STABILITY" if payload.get("kind") == "STABILITY_5SEED" else "T2",
                })
                pred_meta[pid] = {
                    "candidate_id": ci["candidate_id"],
                    "parent_backbone_id": ci.get("parent_backbone_id") or ci["candidate_id"],
                    "parent_cid": ci.get("parent_cid"),
                    "sequence": seq,
                    "seed": seed,
                    "protocol_digest": p_seed["cache_key"],
                    "chains": chains,
                }

        spec = {
            "variant": "full_msa",
            "weights": env_meta.get("weights", ""),
            "sources": recipe["sources"],
            "numerical_mode": recipe["precision"],
            "chunk_size": numerical["chunk_size"],
            **mem_opts,
            "gpu_count": 1,
            "trunk_device": None,
            "predictions": predictions,
            "reused": [],
        }
        (stage_dir / "scoring_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} esmfold2_runner.py scoring_spec.json"
        return cmd, {"pred_meta": pred_meta}

    def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
        job_id = str(job["job_id"])
        payload = json.loads(job.get("payload_json") or "{}")
        kind = str(payload.get("kind") or "")
        host = str(gpu["host"])
        scratch = self.project_root / "runs/_flywheel/scratch" / job_id
        stage_dir = scratch / "stage"
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        if kind == "RFD4_PARTIAL_GEN":
            cmd, stage_meta = self._stage_rfd4_partial(job_id, payload, stage_dir)
        elif kind == "RFD4_DENOVO_GEN":
            cmd, stage_meta = self._stage_rfd4_denovo(job, payload, stage_dir)
        elif kind == "PROTEINMPNN_DESIGN":
            cmd, stage_meta = self._stage_proteinmpnn(job_id, payload, stage_dir)
        elif kind in {"ESMFOLD2_SCORE", "STABILITY_5SEED"}:
            cmd, stage_meta = self._stage_esmfold2(job, payload, stage_dir)
            if not stage_meta.get("pred_meta"):
                shutil.rmtree(scratch, ignore_errors=True)
                return {"status": "SUCCEEDED_CACHED", "error": None}
        else:
            shutil.rmtree(scratch, ignore_errors=True)
            return {"status": "FAILED", "error": f"UNSUPPORTED_JOB_KIND:{kind}"}

        attempt = max(int(payload.get("dispatch_attempt") or 0), int(payload.get("retry_count") or 0)) + 1
        payload["dispatch_attempt"] = attempt
        remote_workdir = (
            f"{self.remote_jobs_base}/{job_id}"
            if attempt <= 1
            else f"{self.remote_jobs_base}/{job_id}-a{attempt}"
        )
        _upload_directory(self.cluster_cfg, host, stage_dir, remote_workdir)
        shutil.rmtree(stage_dir, ignore_errors=True)

        req_gb = float(job["requested_vram_gb"])
        shared = str(gpu.get("status", "FREE")) == "PARTIAL"
        sharing = (self.cluster_cfg.get("gpu_selection_policy") or {}).get("sharing", {})
        budget_gb = (req_gb * float(sharing.get("memory_multiplier", 1.1)) + float(sharing.get("memory_margin_gb", 1.0))) if shared else req_gb
        alloc = {
            "node": gpu.get("node", host),
            "host": host,
            "gpu_index": int(gpu["gpu_index"]),
            "gpu_uuid": str(gpu["gpu_uuid"]),
            "gpu_name": str(gpu.get("gpu_name", "GPU")),
            "status": str(gpu.get("status", "FREE")),
            "free_vram_gb": float(gpu["free_vram_gb"]),
            "shared": shared,
            "memory_budget_mb": math.ceil(budget_gb * 1024),
        }
        plan = {
            "status": "PLANNED",
            "allocation": alloc,
            "job_id": job_id,
            "workdir": remote_workdir,
            "command": cmd,
            "min_vram_gb": req_gb,
            "job_dir": f"{remote_workdir}/.cluster-jobs/{job_id}-a{attempt}",
        }
        try:
            launched = cm.launch_job(self.cluster_cfg, plan)
        except Exception as exc:
            payload["cluster_error"] = str(exc)[:300]
            payload["stage_meta"] = stage_meta
            return {
                "status": "BLOCKED",
                "pid": None,
                "remote_workdir": remote_workdir,
                "payload_json": json.dumps(payload, ensure_ascii=False),
                "error": str(exc)[:300],
            }
        payload["cluster_plan"] = launched
        payload["stage_meta"] = stage_meta
        return {
            "status": "RUNNING" if launched["status"] in {"STARTING", "RUNNING", "SUCCEEDED"} else launched["status"],
            "pid": launched.get("pid"),
            "remote_workdir": remote_workdir,
            "payload_json": json.dumps(payload, ensure_ascii=False),
            "error": None if launched["status"] != "BLOCKED" else "Remote GPU reservation BLOCKED",
        }

    def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(job.get("payload_json") or "{}")
        plan = payload.get("cluster_plan")
        if not plan:
            return {"status": "FAILED", "n_preds_done": 0, "error": "Missing cluster_plan"}
        obs = cm.inspect_job(self.cluster_cfg, plan)
        st = obs.get("status", "UNKNOWN")
        if st in {"UNREACHABLE", "UNKNOWN", "STARTING", "WAITING_INPUTS"}:
            mapped = "RUNNING"
        else:
            mapped = st
        done_cnt = 0
        for line in (obs.get("stdout.log") or "").splitlines():
            if '"SUCCEEDED"' in line:
                done_cnt += 1
        return {
            "status": mapped,
            "n_preds_done": done_cnt,
            "error": obs.get("reason") or obs.get("dispatch_error") or (obs.get("stderr.log") or "")[-300:],
        }

    def _collect_archive(self, job: dict[str, Any], scratch_dir: Path) -> tuple[dict[str, Any], Path, Path]:
        payload = json.loads(job.get("payload_json") or "{}")
        plan = payload["cluster_plan"]
        scratch_dir.mkdir(parents=True, exist_ok=True)
        cm.collect_job(
            self.cluster_cfg,
            plan,
            scratch_dir / "collected",
            artifacts=["execution.json", "outputs.tar.gz"],
            require_artifacts=True,
        )
        tar_dst = scratch_dir / "outputs.tar.gz"
        shutil.move(str(scratch_dir / "collected/artifacts/outputs.tar.gz"), str(tar_dst))
        execution = json.loads((scratch_dir / "collected/artifacts/execution.json").read_text(encoding="utf-8"))
        extract_dir = scratch_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_dst, "r:gz") as tar:
            tar.extractall(extract_dir, filter="data")
        return execution, extract_dir, payload

    def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]] | dict[str, Any]:
        execution, extract_dir, payload = self._collect_archive(job, scratch_dir)
        return self._settle_extracted_outputs(job, execution, extract_dir, payload)

    def _settle_extracted_outputs(
        self,
        job: dict[str, Any],
        execution: dict[str, Any],
        extract_dir: Path,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]] | dict[str, Any]:
        job_id = str(job["job_id"])
        kind = str(payload.get("kind") or "")
        meta = payload.get("stage_meta") or {}

        if kind in {"RFD4_PARTIAL_GEN", "RFD4_DENOVO_GEN"}:
            vhh_design = meta.get("vhh_design")
            target_rfd4_chains = set(meta.get("target_rfd4_chains") or [])
            if not target_rfd4_chains and meta.get("rfd4_target_map"):
                target_rfd4_chains = {str(r["rfd4_chain"]) for r in meta["rfd4_target_map"]}
            handoff_dir = self.project_root / "runs/_flywheel/scratch" / f"handoff_{job_id}"
            handoff_dir.mkdir(parents=True, exist_ok=True)
            cifs = sorted((extract_dir / "output").glob("backbone_*.cif"))
            backbones = []
            for idx, cif_p in enumerate(cifs):
                st = gemmi.read_structure(str(cif_p))
                if meta.get("binder_chain"):
                    b_chain_name = str(meta["binder_chain"])
                else:
                    non_t = [
                        ch.name
                        for ch in st[0]
                        if ch.name not in target_rfd4_chains
                        and any(r.het_flag == "A" and r.find_atom("CA", "*") is not None for r in ch)
                    ]
                    if len(non_t) != 1:
                        continue
                    b_chain_name = non_t[0]
                b_ch = st[0].find_chain(b_chain_name)
                if b_ch is None:
                    continue
                res = [r for r in b_ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
                if not res:
                    continue
                bseq = "".join(gemmi.find_tabulated_residue(r.name).one_letter_code or "X" for r in res)

                if vhh_design:
                    fw_pos = vhh_design.get("framework_positions")
                    des_pos = vhh_design.get("design_positions")
                    if fw_pos is None or des_pos is None:
                        cif_masks = extract_cif_sequence_masks(cif_p, b_chain_name)
                        if cif_masks is None:
                            continue
                        des_pos, fw_pos = cif_masks
                    fw_actual = "".join(bseq[p - 1] for p in fw_pos if p <= len(bseq))
                    if fw_actual != vhh_design["expected_framework_seq"]:
                        continue
                    eff_design_pos = [int(p) for p in des_pos]
                    eff_fw_pos = [int(p) for p in fw_pos]
                else:
                    raw_des = meta.get("design_positions")
                    eff_design_pos = [int(p) for p in raw_des] if raw_des else list(range(1, len(res) + 1))
                    eff_fw_pos = []

                pdb_out = handoff_dir / f"rfd4_{job_id}_{idx:02d}.pdb"
                st.write_pdb(str(pdb_out))
                backbones.append({
                    "backbone_id": f"{job_id}-b{idx:02d}",
                    "pdb_path": str(pdb_out),
                    "binder_chain": b_chain_name,
                    "design_positions": eff_design_pos,
                    "framework_positions": eff_fw_pos,
                    "expected_framework_seq": vhh_design["expected_framework_seq"] if vhh_design else None,
                })
            if not backbones:
                shutil.rmtree(handoff_dir, ignore_errors=True)
                return {
                    "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                    "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                    "summary": {"produced": 0, "empty_reason": "ZERO_VALID_BACKBONES"},
                    "empty_reason": "ZERO_VALID_BACKBONES",
                    "next_jobs": [],
                }
            mpnn_job = {
                "kind": "PROTEINMPNN_DESIGN",
                "environment": "env_proteinmpnn",
                "requested_vram_gb": 1.5,
                "n_preds": len(backbones) * int(payload.get("mpnn_count", 4)),
                "backbones": backbones,
                "mpnn_count": int(payload.get("mpnn_count", 4)),
                "temperature": float(payload.get("temperature", 0.15)),
                "seed": int(payload.get("seed", 42)),
                "molecule_type": payload.get("molecule_type", "VHH"),
                "handoff_dir": str(handoff_dir),
                "max_esmfold_candidates": int(payload.get("max_esmfold_candidates", 6)),
            }
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {"produced": len(backbones)},
                "next_jobs": [mpnn_job],
            }

        if kind == "PROTEINMPNN_DESIGN":
            from src.core.clustering import resolve_cluster_id

            t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (job["target_id"],))[0]
            mtype = str(t_row["molecule_type"])
            # Exclude rows belonging to this exact job's backbones so settlement replay never self-duplicates
            own_cids = {
                f"{bb['backbone_id']}-s{idx:02d}"
                for bb in payload["backbones"]
                for idx in range(1, int(payload.get("mpnn_count", 16)) + 5)
            }
            seen_seqs = {
                r["sequence"]
                for r in self.store.query_all(
                    "SELECT candidate_id, sequence FROM candidates WHERE target_id=?", (job["target_id"],)
                )
                if str(r["candidate_id"]) not in own_cids
            }
            passing: list[dict[str, Any]] = []
            n_total = 0
            n_dup = 0
            reason_counts: dict[str, int] = {}
            for bb in payload["backbones"]:
                fa_path = extract_dir / "output/seqs" / f"{Path(bb['pdb_path']).stem}.fa"
                if not fa_path.is_file():
                    continue
                recs = parse_fasta_records(fa_path.read_text(encoding="utf-8"))
                for sidx, (hdr, seq) in enumerate(recs[1:], 1):
                    n_total += 1
                    seq = seq.strip().upper()
                    cid = f"{bb['backbone_id']}-s{sidx:02d}"
                    ok, reasons = run_t0_checks(
                        seq,
                        molecule_type=mtype,
                        len_min=int(t_row["len_min"]),
                        len_max=int(t_row["len_max"]),
                        expected_fw_positions=bb.get("framework_positions"),
                        expected_fw_seq=bb.get("expected_framework_seq"),
                    )
                    if seq in seen_seqs:
                        n_dup += 1
                        if ok:
                            ok = False
                        if "DUPLICATE_SEQUENCE" not in reasons:
                            reasons.append("DUPLICATE_SEQUENCE")
                    for rsn in reasons:
                        reason_counts[rsn] = reason_counts.get(rsn, 0) + 1
                    cluster_id = resolve_cluster_id(
                        self.store,
                        str(job["target_id"]),
                        seq,
                        molecule_type=mtype,
                    )
                    if ok:
                        seen_seqs.add(seq)
                        passing.append({
                            "candidate_id": cid,
                            "sequence": seq,
                            "parent_backbone_id": bb["backbone_id"],
                            "cluster_id": cluster_id,
                        })
                    self.store.record_candidate(
                        cid,
                        target_id=str(job["target_id"]),
                        arm_id=str(job["arm_id"]),
                        parent_backbone_id=str(bb["backbone_id"]),
                        cluster_id=cluster_id,
                        sequence=seq,
                        t0_pass=ok,
                        rejection_reasons=reasons,
                        retention_tier="AUDIT_ONLY",
                    )
            if payload.get("handoff_dir"):
                shutil.rmtree(Path(payload["handoff_dir"]), ignore_errors=True)
            cap = int(payload.get("max_esmfold_candidates", 6))
            selected = passing[:cap]
            next_jobs = []
            if selected:
                next_jobs.append({
                    "kind": "ESMFOLD2_SCORE",
                    "environment": "env_esmfold2_full",
                    "requested_vram_gb": float(t_row["calibrated_vram_gb"] or 18.0),
                    "n_preds": len(selected),
                    "candidates": selected,
                    "seeds": [42],
                })
            empty_reason = None
            if not selected:
                if n_total == 0:
                    empty_reason = "MISSING_MPNN_FASTA"
                elif reason_counts:
                    top_rsn = max(reason_counts.items(), key=lambda kv: kv[1])[0]
                    empty_reason = f"ALL_T0_REJECTED:{top_rsn}"
                else:
                    empty_reason = "ZERO_SELECTED_CANDIDATES"
            return {
                "peak_vram_mb": execution.get("peak_job_memory_mb") or execution.get("peak_device_memory_mb"),
                "wall_time_sec": float(execution.get("wall_time_sec") or 0.0),
                "summary": {
                    "produced": n_total,
                    "t0_pass": len(passing),
                    "duplicate_count": n_dup,
                    "scheduled_score": len(selected),
                    **({"empty_reason": empty_reason} if empty_reason else {}),
                },
                **({"empty_reason": empty_reason} if empty_reason else {}),
                "next_jobs": next_jobs,
            }

        # Scoring jobs (ESMFOLD2_SCORE / STABILITY_5SEED)
        return self._score_extracted_esmfold2(job, extract_dir, payload)

    def _score_extracted_esmfold2(
        self,
        job: dict[str, Any],
        extract_dir: Path,
        payload: dict[str, Any],
    ) -> list[dict[str, Any]]:
        meta = payload.get("stage_meta") or {}
        kind = str(payload.get("kind") or "")
        manifest_preds = json.loads((extract_dir / "output/predictions.json").read_text(encoding="utf-8"))
        pred_meta = meta.get("pred_meta") or {}
        spec_by_pid: dict[str, dict[str, Any]] | None = None
        scored_records: list[dict[str, Any]] = []
        for p in manifest_preds:
            pid = str(p["prediction_id"])
            pm = pred_meta.get(pid)
            if pm is None:
                if spec_by_pid is None:
                    spec_by_pid = {}
                    payload_cands = {
                        str(item["candidate_id"]): item
                        for item in (payload.get("candidates") or ())
                        if isinstance(item, dict) and item.get("candidate_id")
                    }
                    spec_path = extract_dir / "scoring_spec.json"
                    if spec_path.is_file():
                        try:
                            spec_doc = json.loads(spec_path.read_text(encoding="utf-8"))
                            for sp in (spec_doc.get("predictions") or ()):
                                sp_id = str(sp.get("prediction_id") or "")
                                if not sp_id:
                                    continue
                                sp_cid = str(sp["candidate_id"])
                                sp_chains = sp.get("chains") or []
                                binder_seq = next(
                                    (str(c.get("sequence") or "") for c in sp_chains if c.get("role") == "binder"),
                                    "",
                                )
                                proto = sp.get("protocol") or {}
                                raw_seed = proto.get("seed")
                                seed_val = int(raw_seed) if (raw_seed is not None and raw_seed != "") else 42
                                c_item = payload_cands.get(sp_cid)
                                p_bb = c_item.get("parent_backbone_id") if c_item is not None else None
                                has_p_cid = bool(c_item is not None and "parent_cid" in c_item)
                                p_cid = c_item.get("parent_cid") if has_p_cid else None
                                if (p_bb is None or not has_p_cid) and getattr(self, "store", None) is not None:
                                    db_rows = self.store.query_all(
                                        "SELECT parent_backbone_id, parent_cid FROM candidates WHERE candidate_id=?",
                                        (sp_cid,),
                                    )
                                    if db_rows:
                                        if p_bb is None and db_rows[0].get("parent_backbone_id"):
                                            p_bb = db_rows[0]["parent_backbone_id"]
                                        if not has_p_cid:
                                            p_cid = db_rows[0].get("parent_cid")
                                            has_p_cid = True
                                p_bb_str = str(p_bb or sp.get("parent_backbone_id") or sp_cid)
                                if not has_p_cid and p_cid is None and "parent_cid" in sp:
                                    p_cid = sp.get("parent_cid")
                                spec_by_pid[sp_id] = {
                                    "candidate_id": sp_cid,
                                    "parent_backbone_id": p_bb_str,
                                    "parent_cid": p_cid,
                                    "sequence": binder_seq,
                                    "seed": seed_val,
                                    "protocol_digest": str(proto.get("cache_key") or ""),
                                    "chains": sp_chains,
                                }
                        except Exception:
                            pass
                pm = spec_by_pid[pid]
            struct_p = extract_dir / p["structure_path"]
            pae_p = extract_dir / p["pae_path"]
            tok_p = extract_dir / p["chain_token_map"]
            with np.load(pae_p, allow_pickle=False) as d:
                pae = np.asarray(d["pae"], dtype=np.float32)
                plddt_vec = np.asarray(d["plddt"], dtype=np.float32)
            tokens = json.loads(tok_p.read_text(encoding="utf-8"))
            ic = interface_confidence(pae, tokens, pm["chains"], 10.0)
            b_idx = [t["token_index"] for t in tokens if t["chain_id"] in {c["id"] for c in pm["chains"] if c["role"] == "binder"}]
            scored_records.append({
                "candidate_id": pm["candidate_id"],
                "prediction_id": pid,
                "arm_id": job["arm_id"],
                "parent_backbone_id": pm["parent_backbone_id"],
                "parent_cid": pm.get("parent_cid"),
                "sequence": pm["sequence"],
                "protocol_digest": pm["protocol_digest"],
                "seed": int(pm["seed"]),
                "tier": p.get("tier") or ("T2_STABILITY" if kind == "STABILITY_5SEED" else "T2"),
                "ipsae_min": float(ic["ipsae_min"]),
                "plddt_binder": float(plddt_vec[b_idx].mean()),
                "plddt_complex": float(plddt_vec.mean()),
                "peak_vram_mb": float(p.get("peak_vram_mb") or 0.0),
                "inference_sec": float(p.get("inference_sec") or 0.0),
                "structure_path": str(struct_p),
                "confidence_path": str(pae_p),
                "pae": pae,
                "plddt_vec": plddt_vec,
                "tokens": tokens,
                "input_chains": pm["chains"],
                "t0_pass": True,
            })
        return scored_records

    def cleanup_remote(self, job: dict[str, Any]) -> None:
        rw = str(job.get("remote_workdir") or "")
        host = str(job.get("host") or "")
        if not rw or not host:
            return
        if not rw.startswith(self.remote_jobs_base + "/") or ".." in Path(rw).parts:
            raise ValueError(f"Unsafe remote_workdir refused: {rw!r}")
        res = cm.ssh_run(self.cluster_cfg, host, f"rm -rf {shlex.quote(rw)}", timeout=60)
        if res is not None and int(getattr(res, "returncode", 0)) != 0:
            err_detail = str(getattr(res, "stderr", "") or getattr(res, "stdout", "") or "").strip()[:300]
            raise RuntimeError(f"SSH cleanup_remote failed on {host} (rc={res.returncode}): {err_detail}")


class DualEngineWorkGenerator:
    """Produces Track A (RFD4 Partial Diffusion) & Track B (Local 6-Site CDR Evolution) batches."""

    def __init__(self, project_root: Path | None = None):
        self.project_root = Path(project_root).resolve() if project_root else None

    def _resolve_asset(self, raw_path: str | Path | None) -> Path | None:
        if not raw_path:
            return None
        p = Path(raw_path)
        if p.is_file():
            return p
        if not p.is_absolute() and self.project_root is not None:
            cand = self.project_root / p
            if cand.is_file():
                return cand
        return None

    def produce_next_batch(self, arm: dict[str, Any], store: FlywheelStore) -> dict[str, Any] | None:
        recipe = json.loads(arm.get("recipe_json") or "{}")
        round_idx = int(arm.get("round_idx") or 0)
        max_rounds = recipe.get("max_rounds")
        if max_rounds is not None and round_idx >= int(max_rounds):
            return None

        target_id = str(arm["target_id"])
        target = store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        mode = str(arm["engine_mode"]).upper()

        if mode == "BREADTH_DE_NOVO":
            batch: dict[str, Any] = {
                "kind": "RFD4_DENOVO_GEN",
                "environment": "env_rfd4",
                "requested_vram_gb": float(recipe.get("rfd4_vram_gb", 6.0)),
                "n_preds": int(recipe.get("count", 4)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 4)),
                "mpnn_count": int(recipe.get("mpnn_count", 9)),
                "temperature": float(recipe.get("temperature", 0.15)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 9)),
            }
            for opt_key in ("design_loops", "framework", "binder_length", "target_pdb", "recycle_strategy", "max_target_chains"):
                if recipe.get(opt_key) is not None:
                    batch[opt_key] = recipe[opt_key]
            return batch

        if mode in {"BINDCRAFT2_DESIGN", "BINDCRAFT2"}:
            return {
                "kind": "BINDCRAFT2_GEN",
                "environment": "env_bindcraft2",
                "requested_vram_gb": float(recipe.get("vram_gb", 14.0)),
                "n_preds": int(recipe.get("count", 4)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 4)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 8)),
            }

        if mode in {"PPIFLOW_GEN", "PPIFLOW"}:
            return {
                "kind": "PPIFLOW_GEN",
                "environment": "env_ppiflow",
                "requested_vram_gb": float(recipe.get("vram_gb", 12.0)),
                "n_preds": int(recipe.get("count", 4)),
                "molecule_type": str(target["molecule_type"]),
                "epitope_id": str(arm.get("epitope_id") or "E1"),
                "hotspots": list(recipe.get("hotspots") or []),
                "count": int(recipe.get("count", 4)),
                "mpnn_count": int(recipe.get("mpnn_count", 6)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 6)),
            }

        if mode == "POINT_POLISH":
            from src.core.clustering import resolve_cluster_id
            from src.science.generators.point_polish import SUBSTITUTIONS

            top = store.top_candidates(target_id, limit=15)
            min_polish = float(recipe.get("min_ipsae", 0.50))
            picked = None
            for c in top:
                sc = float(c["ipsae_worst"] if c.get("ipsae_worst") is not None else (c.get("ipsae_mean") or 0.0))
                if sc >= min_polish and c.get("sequence"):
                    picked = (c, sc)
                    break
            if picked is None:
                return None
            parent_c, p_ipsae = picked
            p_cid = str(parent_c["candidate_id"])
            p_seq = str(parent_c["sequence"]).strip().upper()
            existing = {
                r["sequence"]
                for r in store.query_all("SELECT sequence FROM candidates WHERE target_id=?", (target_id,))
            }
            max_variants = int(recipe.get("n_variants", 4))
            # Pick conservative interior positions avoiding Cys and VHH FR1/FR4 edges
            lo = 26 if str(target["molecule_type"]).upper() == "VHH" else 3
            hi = max(lo + 1, len(p_seq) - (14 if str(target["molecule_type"]).upper() == "VHH" else 3))
            cand_specs = []
            step = max(1, (hi - lo) // max(1, max_variants * 2))
            idx_cursor = lo + (round_idx * 3) % max(1, hi - lo)
            for k in range(hi - lo):
                pos = lo + ((idx_cursor - lo + k * step) % (hi - lo))
                wt = p_seq[pos]
                if wt == "C":
                    continue
                for alt in SUBSTITUTIONS.get(wt, ()):
                    if alt == "C" or alt == wt:
                        continue
                    mut_seq = p_seq[:pos] + alt + p_seq[pos + 1 :]
                    if mut_seq in existing:
                        continue
                    ok_t0, reasons = run_t0_checks(
                        mut_seq,
                        molecule_type=str(target["molecule_type"]),
                        len_min=int(target["len_min"]),
                        len_max=int(target["len_max"]),
                    )
                    cid = f"{arm['arm_id']}-r{round_idx + 1}-p{pos + 1}{alt}"
                    p_cluster = resolve_cluster_id(
                        store,
                        target_id,
                        mut_seq,
                        molecule_type=str(target["molecule_type"]),
                        parent_cid=p_cid,
                    )
                    store.record_candidate(
                        cid,
                        target_id=target_id,
                        arm_id=str(arm["arm_id"]),
                        parent_backbone_id=p_cid,
                        parent_cid=p_cid,
                        cluster_id=p_cluster,
                        sequence=mut_seq,
                        generation_round=round_idx + 1,
                        t0_pass=ok_t0,
                        rejection_reasons=reasons,
                        retention_tier="AUDIT_ONLY",
                    )
                    existing.add(mut_seq)
                    if ok_t0:
                        cand_specs.append({
                            "candidate_id": cid,
                            "sequence": mut_seq,
                            "parent_backbone_id": p_cid,
                            "parent_cid": p_cid,
                            "mutations": [f"{wt}{pos + 1}{alt}"],
                        })
                    break
                if len(cand_specs) >= max_variants:
                    break
            if not cand_specs:
                return None
            return {
                "kind": "ESMFOLD2_SCORE",
                "environment": "env_esmfold2_full",
                "requested_vram_gb": float(target["calibrated_vram_gb"] or 18.0),
                "n_preds": len(cand_specs),
                "parent_records": [{"candidate_id": p_cid, "sequence": p_seq, "ipsae_min": p_ipsae}],
                "candidates": cand_specs,
                "seeds": [42],
            }

        if mode == "PARTIAL_DIFFUSION":
            parent_cif = self._resolve_asset(recipe.get("parent_cif"))
            if parent_cif is None:
                top = store.top_candidates(target_id, limit=20)
                for c in top:
                    resolved = self._resolve_asset(c.get("cif_relpath"))
                    if resolved is not None:
                        parent_cif = resolved
                        break
            if parent_cif is None:
                return None
            return {
                "kind": "RFD4_PARTIAL_GEN",
                "environment": "env_rfd4",
                "requested_vram_gb": float(recipe.get("rfd4_vram_gb", 5.5)),
                "n_preds": int(recipe.get("count", 2)),
                "parent_cif": str(parent_cif),
                "molecule_type": str(target["molecule_type"]),
                "partial_fraction": float(recipe.get("partial_fraction", 0.05)),
                "count": int(recipe.get("count", 2)),
                "mpnn_count": int(recipe.get("mpnn_count", 4)),
                "temperature": float(recipe.get("temperature", 0.15)),
                "seed": int(recipe.get("seed", 42)) + round_idx * 100,
                "max_esmfold_candidates": int(recipe.get("max_esmfold_candidates", 6)),
            }

        if mode in {"LOCAL_CDR_EVOLVE", "CDR_EVOLUTION"}:
            min_ipsae = float(recipe.get("min_ipsae", 0.35))
            max_ipsae = float(recipe.get("max_ipsae", 0.65))
            survivors = list(recipe.get("survivors") or [])
            tok_p = self._resolve_asset(recipe.get("parent_token_map"))
            if survivors:
                parent = survivors[0]
                p_cid = parent["candidate_id"]
                p_seq = parent["sequence"]
                p_ipsae = float(parent["ipsae_min"])
                c_rows = store.query_all("SELECT cif_relpath, pae_u8_relpath FROM candidates WHERE candidate_id=?", (p_cid,))
                cif_p = self._resolve_asset(c_rows[0]["cif_relpath"] if c_rows and c_rows[0]["cif_relpath"] else recipe.get("parent_cif"))
                conf_p = self._resolve_asset(c_rows[0]["pae_u8_relpath"] if c_rows and c_rows[0]["pae_u8_relpath"] else recipe.get("parent_confidence_npz"))
            elif recipe.get("parent_candidate_id") and recipe.get("parent_sequence"):
                p_cid = str(recipe["parent_candidate_id"])
                p_seq = str(recipe["parent_sequence"])
                p_ipsae = float(recipe["parent_ipsae_min"])
                cif_p = self._resolve_asset(recipe.get("parent_cif"))
                conf_p = self._resolve_asset(recipe.get("parent_confidence_npz"))
            else:
                # Auto-select strongest eligible parent that has both CIF and quantized PAE on disk
                picked = None
                for c in store.top_candidates(target_id, limit=30):
                    cand_score = float(c["ipsae_worst"] if c.get("ipsae_worst") is not None else (c.get("ipsae_mean") or 0.0))
                    ok_e, _ = is_eligible_for_local_cdr_evolve(
                        cand_score,
                        is_converged=bool(recipe.get("early_stop", False)),
                        min_ipsae=min_ipsae,
                        max_ipsae=max_ipsae,
                    )
                    if not ok_e:
                        continue
                    cp = self._resolve_asset(c.get("cif_relpath"))
                    pp = self._resolve_asset(c.get("pae_u8_relpath"))
                    if cp is not None and pp is not None:
                        picked = (c, cand_score, cp, pp)
                        break
                if picked is None:
                    return None
                c_row, p_ipsae, cif_p, conf_p = picked
                p_cid = str(c_row["candidate_id"])
                p_seq = str(c_row["sequence"])

            ok_elig, _ = is_eligible_for_local_cdr_evolve(
                p_ipsae,
                is_converged=bool(recipe.get("early_stop", False)),
                min_ipsae=min_ipsae,
                max_ipsae=max_ipsae,
            )
            if not ok_elig or cif_p is None or conf_p is None:
                return None

            pae, plddt, tokens, chains = _load_pae_plddt_and_tokens(
                cif_p, conf_p, tok_p, target_chains_hint=recipe.get("target_chains")
            )
            site_plan = select_editable_cdr_sites(
                cif_p, pae, plddt, tokens, chains, p_seq,
                molecule_type=str(target["molecule_type"]),
                n_sites=int(recipe.get("n_sites", 6)),
            )
            existing = {
                r["sequence"]
                for r in store.query_all("SELECT sequence FROM candidates WHERE target_id=?", (target_id,))
            }
            variants = generate_round_variants(
                p_seq,
                site_plan,
                n_targeted=int(recipe.get("n_targeted", 3)),
                n_explore=int(recipe.get("n_explore", 1)),
                seed=int(recipe.get("seed", 42)) + round_idx,
                existing_sequences=existing,
            )
            if not variants:
                return None

            from src.core.clustering import resolve_cluster_id

            cand_specs = []
            for v in variants:
                cid = f"{arm['arm_id']}-r{round_idx + 1}-{v['variant_id']}"
                ok_t0, reasons = run_t0_checks(
                    v["sequence"],
                    molecule_type=str(target["molecule_type"]),
                    len_min=int(target["len_min"]),
                    len_max=int(target["len_max"]),
                )
                v_cluster = resolve_cluster_id(
                    store,
                    target_id,
                    v["sequence"],
                    molecule_type=str(target["molecule_type"]),
                    parent_cid=p_cid,
                )
                store.record_candidate(
                    cid,
                    target_id=target_id,
                    arm_id=str(arm["arm_id"]),
                    parent_backbone_id=p_cid,
                    parent_cid=p_cid,
                    cluster_id=v_cluster,
                    sequence=v["sequence"],
                    generation_round=round_idx + 1,
                    t0_pass=ok_t0,
                    rejection_reasons=reasons,
                    retention_tier="AUDIT_ONLY",
                )
                if ok_t0:
                    cand_specs.append({
                        "candidate_id": cid,
                        "sequence": v["sequence"],
                        "parent_backbone_id": p_cid,
                        "parent_cid": p_cid,
                        "kind": v["kind"],
                        "mutations": v["mutations"],
                    })
            if not cand_specs:
                return None

            return {
                "kind": "ESMFOLD2_SCORE",
                "environment": "env_esmfold2_full",
                "requested_vram_gb": float(target["calibrated_vram_gb"] or 18.0),
                "n_preds": len(cand_specs),
                "evolution_round": round_idx + 1,
                "parent_records": [{"candidate_id": p_cid, "sequence": p_seq, "ipsae_min": p_ipsae}],
                "candidates": cand_specs,
                "seeds": [42],
                "targeted_sites": site_plan["targeted_sites"],
            }

        return None

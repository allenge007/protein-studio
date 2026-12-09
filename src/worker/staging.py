"""Pure-Python scientific job staging, target prep, hotspot/framework resolution, and T0 checks."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import shutil
from typing import Any
import uuid

import gemmi
import numpy as np
import yaml

from src.core.store import FlywheelStore
from src.science.generators.bindcraft2 import (
    build_bindcraft2_campaign_config,
    load_bindcraft2_generator_defaults,
    prepare_bindcraft2_target,
)
from src.science.generators.ppiflow import (
    format_ppiflow_cdr_length,
    prepare_ppiflow_target,
    strip_vhh_cdrs_for_ppiflow,
)
from src.science.generators.rfd4 import (
    build_vhh_contig_and_layout,
    extract_cif_sequence_masks,
    map_hotspots_to_rfd4,
    prepare_rfd4_partial_complex,
    resolve_vhh_framework_metadata,
    split_target_fragments,
    validate_partial_fraction,
)
from src.science.generators.target_crop import crop_target_around_hotspots
from src.science.scoring.diagnostics import dequantize_pae_u8
from src.science.scoring.jobs import recommended_full_memory_options
from src.science.scoring.protocol import file_digest, make_protocol, msa_digest

_AA20 = set("ACDEFGHIKLMNPQRSTVWY")
_VHH_FR1_PREFIXES = ("QVQL", "EVQL", "DVQL", "QITL", "QQQL")
_NGLYC_RE = re.compile(r"N[^P][ST]")
_VHH_FRAMEWORK_ROTATION = (
    "7eow_caplacizumab.pdb",
    "5vnv_nbb201.pdb",
    "7n0r_c2.pdb",
    "5imm_vhh.pdb",
    "h-NbBCII10.pdb",
)
# Verified rigid surface epitopes (UniProt numbering matching target_input.json) used when a
# large flexible target has no explicit hotspots in the arm recipe.
_CURATED_EPITOPE_HOTSPOTS: dict[str, dict[str, list[str]]] = {
    "EGFR": {
        # Domain III cetuximab/7D12/9G8 rigid beta-helix surface (UniProt P00533-1, mature +24)
        "E1": ["A379", "A408", "A433", "A442", "A467", "A491", "A492"],
        "E2": ["A379", "A408", "A433", "A442", "A467", "A491", "A492"],
        "D3": ["A379", "A408", "A433", "A442", "A467", "A491", "A492"],
    },
}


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



class ScienceJobStagingMixin:
    """Zero-SSH staging helpers for RFD4, BindCraft2, PPIFlow, ProteinMPNN, and official ESMFold2."""

    project_root: Path
    store: FlywheelStore
    envs: dict[str, Any]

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

    def _resolve_target_hotspots(
        self,
        target_id: str,
        t_row: dict[str, Any],
        payload: dict[str, Any],
        raw_target_pdb: Path,
        *,
        max_hotspots: int = 7,
    ) -> list[str]:
        """Resolve valid target hotspots in raw_target_pdb coordinate space.

        Priority:
          1. Explicit recipe hotspots (filtered/mapped onto raw_target_pdb)
          2. Curated rigid-domain epitope hotspots (e.g. EGFR Domain III avoiding 1-24 signal peptide)
          3. Auto-extracted <5.0A interface contacts from the target's top folded complex CIF
          4. Surface-centroid fallback residues from raw_target_pdb so cropping/PPIFlow never fails
        """
        st_tgt = gemmi.read_structure(str(raw_target_pdb))
        avail_keys: set[tuple[str, int]] = set()
        chain_order: list[str] = []
        ordered_res: list[tuple[str, int, tuple[float, float, float]]] = []
        if st_tgt and st_tgt[0]:
            for ch in st_tgt[0]:
                res_list = [r for r in ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None]
                if not res_list:
                    continue
                chain_order.append(ch.name)
                for r in res_list:
                    num = int(r.seqid.num)
                    avail_keys.add((ch.name, num))
                    ca = r.find_atom("CA", "*")
                    ordered_res.append((ch.name, num, (ca.pos.x, ca.pos.y, ca.pos.z)))
        if not avail_keys:
            return []

        first_ch = chain_order[0]

        def _filter_valid(raw_tokens: list[str]) -> list[str]:
            out: list[str] = []
            for tok in raw_tokens:
                m = re.match(r"^([A-Za-z0-9]+?)(-?\d+)[A-Za-z]?$", str(tok).strip())
                if not m:
                    continue
                ch, num = m.group(1), int(m.group(2))
                if (ch, num) in avail_keys:
                    norm = f"{ch}{num}"
                elif (first_ch, num) in avail_keys:
                    # Homomer protomer fallback (e.g. TFR1 chain B contact mapped onto kept chain A)
                    norm = f"{first_ch}{num}"
                else:
                    continue
                if norm not in out:
                    out.append(norm)
            return out[:max_hotspots]

        explicit = _filter_valid(list(payload.get("hotspots") or []))
        if explicit:
            return explicit

        ep_key = str(payload.get("epitope_id") or "E1").strip().upper()
        curated_map = _CURATED_EPITOPE_HOTSPOTS.get(str(target_id).upper()) or {}
        curated = _filter_valid(curated_map.get(ep_key) or curated_map.get("E1") or [])
        if curated:
            return curated

        # Auto-extract interface contacts from the target's strongest folded complex CIF
        try:
            top_cands = self.store.top_candidates(target_id, limit=15, prefer_verified_5seed=True)
            cif_path: Path | None = None
            for c in top_cands:
                raw_p = c.get("cif_relpath")
                if not raw_p:
                    continue
                p = Path(str(raw_p))
                cand_p = p if p.is_absolute() else (self.project_root / p)
                if cand_p.is_file():
                    cif_path = cand_p
                    break
            if cif_path is not None:
                shared_dir = Path(t_row["shared_dir"])
                if not shared_dir.is_absolute():
                    shared_dir = self.project_root / shared_dir
                ti_p = shared_dir / "target_input.json"
                decl_chains: list[dict[str, Any]] = []
                r0, r1 = 1, 0
                if ti_p.is_file():
                    ti = json.loads(ti_p.read_text(encoding="utf-8"))
                    decl_chains = list(ti.get("chains") or [])
                    rr = ti.get("residue_range") or [1, 0]
                    if len(rr) == 2:
                        r0, r1 = int(rr[0]), int(rr[1])
                cst = gemmi.read_structure(str(cif_path))
                poly = [
                    (ch, [r for r in ch if r.het_flag == "A" and r.find_atom("CA", "*") is not None])
                    for ch in cst[0]
                ]
                poly = [(ch, rs) for ch, rs in poly if rs]
                if len(poly) >= 2:
                    n_t = len(decl_chains) if (decl_chains and len(decl_chains) < len(poly)) else (len(poly) - 1)
                    t_entries = poly[:n_t]
                    _, b_rs = poly[-1]
                    b_ca = [r.find_atom("CA", "*").pos for r in b_rs if r.find_atom("CA", "*") is not None]
                    expected_span = (r1 - r0 + 1) if (r1 >= r0 and r0 >= 1) else 0
                    contacts: list[tuple[float, str]] = []
                    for idx, (ch, rs) in enumerate(t_entries):
                        src_cid = str(decl_chains[idx]["id"]) if idx < len(decl_chains) else ch.name
                        use_uni = expected_span > 0 and len(rs) == expected_span
                        for i0, res in enumerate(rs):
                            ca = res.find_atom("CA", "*")
                            if ca is None:
                                continue
                            d = min(ca.pos.dist(bp) for bp in b_ca)
                            if d <= 8.5:
                                uninum = (r0 + i0) if use_uni else (i0 + 1)
                                contacts.append((d, f"{src_cid}{uninum}"))
                    contacts.sort(key=lambda x: x[0])
                    extracted = _filter_valid([tok for _, tok in contacts])
                    if extracted:
                        return extracted
        except Exception:
            pass

        # Deterministic surface-patch fallback (middle third of target structure)
        mid = len(ordered_res) // 2
        lo = max(0, mid - 20)
        hi = min(len(ordered_res), mid + 20)
        step = max(1, (hi - lo) // max(1, min(5, max_hotspots)))
        return [f"{ordered_res[i][0]}{ordered_res[i][1]}" for i in range(lo, hi, step)][:min(5, max_hotspots)]

    def _resolve_vhh_framework_pdb(self, fw_req: str | None) -> Path:
        fw_dir = self.project_root / "configs/frameworks/vhh"
        if fw_req:
            p = Path(fw_req)
            if p.is_file():
                return p
            cand = fw_dir / p.name
            if cand.is_file():
                return cand
        for fallback in ("7eow_caplacizumab.pdb", "h-NbBCII10.pdb"):
            cand = fw_dir / fallback
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"VHH framework PDB not found: {fw_req}")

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
        resolved_hotspots = self._resolve_target_hotspots(target_id, t_row, payload, raw_target_pdb)
        # Crop oversized flexible targets (>420 aa, e.g. 645-aa EGFR with 1-24 signal peptide or 672-aa TFR1)
        # around validated hotspots so RFD4 focuses on rigid target domains instead of random clashes.
        denovo_crop_max = int(payload.get("denovo_crop_residues", 320))
        if resolved_hotspots and not payload.get("disable_denovo_crop"):
            st_check = gemmi.read_structure(str(raw_target_pdb))
            n_res_raw = sum(
                1
                for ch in st_check[0]
                for r in ch
                if r.het_flag == "A" and r.find_atom("CA", "*") is not None
            ) if st_check and st_check[0] else 0
            if n_res_raw > 420 and denovo_crop_max > 0:
                cropped_pdb = stage_dir / "source_target_cropped.pdb"
                crop_target_around_hotspots(
                    raw_target_pdb,
                    resolved_hotspots,
                    cropped_pdb,
                    max_residues=denovo_crop_max,
                )
                raw_target_pdb.unlink(missing_ok=True)
                raw_target_pdb = cropped_pdb

        fragments, target_map = split_target_fragments(
            raw_target_pdb,
            stage_dir / "rfd4_target.pdb",
            exclude_chains={"H"} if is_vhh else None,
        )
        raw_target_pdb.unlink(missing_ok=True)

        mapped_hotspots = self._map_hotspots_best_effort(resolved_hotspots, target_map)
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

    def _stage_bindcraft2(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_bindcraft2"])
        target_id = str(job["target_id"])
        t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        mol_type = str(payload.get("molecule_type") or t_row["molecule_type"] or "VHH")

        raw_target_pdb = self._extract_target_pdb_for_denovo(
            target_id,
            t_row,
            payload,
            stage_dir / "source_target.pdb",
            max_target_residues=int(payload.get("raw_max_target_residues", 720)),
        )
        resolved_hotspots = self._resolve_target_hotspots(target_id, t_row, payload, raw_target_pdb)
        bc_defaults = load_bindcraft2_generator_defaults({}, self.project_root)
        max_res = int(payload.get("max_target_residues") or bc_defaults.get("max_target_residues", 220))
        prep = prepare_bindcraft2_target(
            raw_target_pdb,
            resolved_hotspots,
            stage_dir / "bindcraft2_target.pdb",
            max_residues=max_res,
        )
        raw_target_pdb.unlink(missing_ok=True)

        count = max(1, int(payload.get("count", 2)))
        seed = int(payload.get("seed", 42))
        cfg_override = {
            **bc_defaults,
            "min_trajectories": int(payload.get("min_trajectories", max(4, count * 2))),
            "max_trajectories": int(payload.get("max_trajectories", max(6, count * 3))),
        }
        if payload.get("min_iptm_final") is not None:
            cfg_override["min_iptm_final"] = float(payload["min_iptm_final"])
        len_min = int(t_row.get("len_min") or (100 if mol_type.upper() == "VHH" else 40))
        len_max = int(t_row.get("len_max") or (150 if mol_type.upper() == "VHH" else 100))
        req_len = int(payload.get("binder_length") or bc_defaults.get("binder_length", 65))
        binder_len = max(len_min, min(len_max, req_len)) if mol_type.upper() != "VHH" else None

        campaign_cfg = build_bindcraft2_campaign_config(
            target_pdb="bindcraft2_target.pdb",
            chains=prep["chains"],
            hotspots=prep["hotspots"],
            molecule_type=mol_type,
            count=count,
            seed=seed,
            cfg=cfg_override,
            binder_length=binder_len,
            project_folder="bindcraft_out",
        )
        shutil.copyfile(self.project_root / "src/science/generators/remote_runner.py", stage_dir / "generator_runner.py")
        spec: dict[str, Any] = {
            "adapter": "bindcraft2",
            "source": env_meta.get("source", ""),
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "seed": seed,
            "count": count,
            "molecule_type": mol_type,
            "bindcraft2_target_pdb": "bindcraft2_target.pdb",
            "bindcraft2_target_map": prep["target_map"],
            "bindcraft2_campaign_config": campaign_cfg,
            "hotspots": resolved_hotspots,
        }
        (stage_dir / "generator_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} generator_runner.py generator_spec.json"
        meta = {
            "molecule_type": mol_type,
            "bindcraft2_target_map": prep["target_map"],
            "hotspots": resolved_hotspots,
            "crop_info": {k: v for k, v in (prep.get("crop_info") or {}).items() if k != "kept_keys"},
        }
        return cmd, meta

    def _stage_ppiflow(
        self,
        job: dict[str, Any],
        payload: dict[str, Any],
        stage_dir: Path,
        *,
        env_meta_override: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        env_meta = dict(env_meta_override if env_meta_override is not None else self.envs["env_ppiflow"])
        target_id = str(job["target_id"])
        t_row = self.store.query_all("SELECT * FROM targets WHERE target_id=?", (target_id,))[0]
        mol_type = str(payload.get("molecule_type") or t_row["molecule_type"] or "VHH")
        is_vhh = mol_type.upper() == "VHH"

        raw_target_pdb = self._extract_target_pdb_for_denovo(
            target_id,
            t_row,
            payload,
            stage_dir / "source_target.pdb",
            max_target_residues=int(payload.get("raw_max_target_residues", 720)),
        )
        resolved_hotspots = self._resolve_target_hotspots(target_id, t_row, payload, raw_target_pdb)
        max_res = int(payload.get("max_target_residues", 420))
        cropped_pdb = stage_dir / "cropped_target.pdb"
        crop_target_around_hotspots(raw_target_pdb, resolved_hotspots, cropped_pdb, max_residues=max_res)
        raw_target_pdb.unlink(missing_ok=True)

        target_chain = "C" if is_vhh else "A"
        prep = prepare_ppiflow_target(
            cropped_pdb,
            resolved_hotspots,
            stage_dir / "ppiflow_target.pdb",
            target_chain=target_chain,
        )
        cropped_pdb.unlink(missing_ok=True)
        if not prep.get("specified_hotspots"):
            raise ValueError(f"PPIFlow requires mapped target hotspots for {target_id}")

        shutil.copyfile(self.project_root / "src/science/generators/remote_runner.py", stage_dir / "generator_runner.py")
        count = max(1, int(payload.get("count", 4)))
        seed = int(payload.get("seed", 42))
        spec: dict[str, Any] = {
            "adapter": "ppiflow",
            "source": env_meta.get("source") or env_meta.get("source_dir") or "",
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "seed": seed,
            "count": count,
            "molecule_type": mol_type,
            "ppiflow_target_pdb": "ppiflow_target.pdb",
            "ppiflow_target_chain": target_chain,
            "ppiflow_target_map": prep["target_map"],
            "ppiflow_hotspots": prep["specified_hotspots"],
        }
        if is_vhh:
            fw_src = self._resolve_vhh_framework_pdb(payload.get("framework"))
            fw_info = strip_vhh_cdrs_for_ppiflow(fw_src, stage_dir / "ppiflow_framework.pdb", chain_id="A")
            cdr_spec = format_ppiflow_cdr_length(payload.get("cdr_length") or "H1:6-8,H2:5-7,H3:7-12")
            spec.update(
                mode="nanobody",
                checkpoint_name="nanobody.ckpt",
                config_name="inference_nanobody.yaml",
                framework_pdb="ppiflow_framework.pdb",
                ppiflow_heavy_chain=fw_info["chain_id"],
                ppiflow_cdr_length=cdr_spec,
            )
        else:
            len_min = int(t_row.get("len_min") or 40)
            len_max = int(t_row.get("len_max") or 100)
            s_min = max(len_min, min(len_max, int(payload.get("samples_min_length", 55))))
            s_max = max(s_min, min(len_max, int(payload.get("samples_max_length", 70))))
            spec.update(
                mode="binder",
                checkpoint_name="binder.ckpt",
                config_name="inference_binder.yaml",
                samples_min_length=s_min,
                samples_max_length=s_max,
            )

        (stage_dir / "generator_spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        py_bin = str(env_meta.get("python_bin") or "python3")
        cmd = f"{shlex.quote(py_bin)} generator_runner.py generator_spec.json"
        meta = {
            "mode": spec["mode"],
            "molecule_type": mol_type,
            "ppiflow_target_chain": target_chain,
            "ppiflow_target_map": prep["target_map"],
            "hotspots": resolved_hotspots,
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
        req_mpnn = int(payload.get("mpnn_count", 4))
        is_vhh_mpnn = str(payload.get("molecule_type") or "").upper() == "VHH"
        # Mildly oversample VHH MPNN draws so T0 NGLYC_MOTIF/duplicate filtering still yields full eval batches
        eff_mpnn_count = min(16, max(req_mpnn, req_mpnn + 4)) if is_vhh_mpnn else req_mpnn
        spec = {
            "adapter": "proteinmpnn",
            "source": env_meta.get("source", ""),
            "source_commit": env_meta.get("source_commit", ""),
            "weights": env_meta.get("weights", ""),
            "model_name": str(payload.get("model_name", "v_48_020")),
            "pdb_directory": "pdbs",
            "backbones": backbones_spec,
            "count": eff_mpnn_count,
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

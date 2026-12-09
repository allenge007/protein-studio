"""Regression tests for P0 throughput/parent/PointPolish/LocalCDR fixes and P1 EGFR/BindCraft2/PPIFlow/Director wiring."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gemmi
import numpy as np

from src.compute.hub_provider import ComputeHubProvider, _KIND_TO_HUB_ENV
from src.core.store import FlywheelStore
from src.director.autopilot import build_delta_brief, compute_director_rsi_feedback, evaluate_wake_gate, probe_ready_envs
from src.memory import MemoryStore
from src.science.generators.local_cdr_evolve import advance_evolution_round, resolve_vhh_cdr_positions
from src.science.scoring.diagnostics import quantize_pae_u8
from src.worker.engines import ClusterComputeBackend, DualEngineWorkGenerator
from src.worker.runner import FlywheelRunner, RunnerConfig
from tests.test_phase1_refinement import _make_dummy_complex_cif


def _seed_vhh_target(store: FlywheelStore, root: Path, target_id: str = "EGFR", *, target_len: int = 500) -> tuple[str, Path, Path]:
    shared_dir = root / "runs/_shared_targets" / target_id
    shared_dir.mkdir(parents=True, exist_ok=True)
    # Build a synthetic target_input.json with a long EGFR-like chain A
    (shared_dir / "target_input.json").write_text(
        json.dumps({"chains": [{"id": "A", "role": "target", "sequence": "A" * target_len}]}),
        encoding="utf-8",
    )
    store.upsert_target(
        target_id,
        molecule_type="VHH",
        len_min=100,
        len_max=150,
        construct_sha256=f"sha-{target_id}",
        shared_dir=str(shared_dir),
        ctrl_ipsae_min=0.3588,
        calibrated_vram_gb=18.0,
    )
    assets_dir = root / "runs/_flywheel/assets" / target_id / "elite1"
    assets_dir.mkdir(parents=True, exist_ok=True)
    seq, cif_path = _make_dummy_complex_cif(assets_dir / "s42.cif", target_len=target_len)
    # Give chain A contiguous peptide C->N bond geometry (~1.3A) so fragment splitting treats it as 1 chain
    st = gemmi.read_structure(str(cif_path))
    ch_a = st[0].find_chain("A")
    for idx_r, res in enumerate(ch_a, 1):
        base_y = idx_r * 3.8
        for atom in res:
            if atom.name == "N":
                atom.pos = gemmi.Position(0.0, base_y - 1.25, 0.0)
            elif atom.name == "CA":
                atom.pos = gemmi.Position(0.0, base_y, 0.0)
            elif atom.name == "C":
                atom.pos = gemmi.Position(0.0, base_y + 1.25, 0.0)
            elif atom.name == "O":
                atom.pos = gemmi.Position(1.2, base_y + 1.25, 0.0)
    st.make_mmcif_document().write_file(str(cif_path))
    total_tok = target_len + len(seq)
    pae = np.full((total_tok, total_tok), 8.0, dtype=np.float32)
    # Make CDR-H3 positions (100..107) high-PAE weak interface spots
    for idx in range(target_len + 98, min(total_tok, target_len + 106)):
        pae[idx, :target_len] = 18.0
        pae[:target_len, idx] = 18.0
    plddt = np.full((total_tok,), 82.0, dtype=np.float32)
    pae_path = assets_dir / "s42_pae_u8.npz"
    quantize_pae_u8(pae, plddt, pae_path)
    return seq, cif_path, pae_path


def test_p0_slow_target_concurrency_cap_allows_fast_targets(tmp_path: Path) -> None:
    store = FlywheelStore(tmp_path / "runs/_flywheel/flywheel.sqlite")
    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="s1", shared_dir=str(tmp_path), ctrl_ipsae_min=0.15)
    store.upsert_target("TNFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="s2", shared_dir=str(tmp_path), ctrl_ipsae_min=0.67)
    store.create_arm("arm-tfr1", target_id="TFR1", epitope_id="E1", engine_mode="POINT_POLISH", recipe={})
    store.create_arm("arm-tnfr1", target_id="TNFR1", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})

    # Seed empirical inference latency: TFR1 = 4800s (slow), TNFR1 = 50s (fast)
    store.record_candidate("c-tfr1", target_id="TFR1", arm_id="arm-tfr1", parent_backbone_id="b", sequence="A" * 120, t0_pass=True)
    store.record_prediction("p-tfr1", candidate_id="c-tfr1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.50, inference_sec=4800.0)
    store.record_candidate("c-tnfr1", target_id="TNFR1", arm_id="arm-tnfr1", parent_backbone_id="b", sequence="A" * 120, t0_pass=True)
    store.record_prediction("p-tnfr1", candidate_id="c-tnfr1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.75, inference_sec=50.0)

    # Enqueue 4 TFR1 eval jobs + 2 TNFR1 eval jobs
    for i in range(4):
        store.enqueue_job(
            f"job-tfr1-{i}",
            arm_id="arm-tfr1",
            target_id="TFR1",
            requested_vram_gb=18.0,
            n_preds_planned=1,
            payload={"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full", "candidates": [{"candidate_id": "c-tfr1", "sequence": "A" * 120}], "seeds": [42]},
        )
    for i in range(2):
        store.enqueue_job(
            f"job-tnfr1-{i}",
            arm_id="arm-tnfr1",
            target_id="TNFR1",
            requested_vram_gb=18.0,
            n_preds_planned=1,
            payload={"kind": "ESMFOLD2_SCORE", "environment": "env_esmfold2_full", "candidates": [{"candidate_id": "c-tnfr1", "sequence": "A" * 120}], "seeds": [42]},
        )

    dispatched: list[str] = []

    class _FakeBackend:
        def probe_gpus(self) -> list[dict[str, Any]]:
            return [
                {"host": f"node-{i}", "gpu_index": 0, "free_mb": 23000, "free_vram_gb": 23.0, "eligible": True, "envs": ["env_esmfold2_full"]}
                for i in range(6)
            ]

        def inspect_job(self, job: dict[str, Any]) -> dict[str, Any]:
            return {"status": "RUNNING", "n_preds_done": 0}

        def dispatch_job(self, job: dict[str, Any], gpu: dict[str, Any]) -> dict[str, Any]:
            dispatched.append(str(job["job_id"]))
            return {"status": "RUNNING", "host": gpu["host"], "gpu_index": gpu["gpu_index"], "pid": 1234, "remote_workdir": "/tmp/fake"}

        def collect_and_score(self, job: dict[str, Any], scratch_dir: Path) -> list[dict[str, Any]]:
            return []

        def cleanup_remote(self, job: dict[str, Any]) -> None:
            pass

    cfg = RunnerConfig(
        root_dir=tmp_path / "runs/_flywheel",
        max_concurrent=6,
        max_concurrent_slow_target=2,
        slow_target_eval_sec_threshold=1800.0,
    )
    runner = FlywheelRunner(store, _FakeBackend(), cfg)
    runner.tick()

    tfr1_dispatched = [j for j in dispatched if j.startswith("job-tfr1-")]
    tnfr1_dispatched = [j for j in dispatched if j.startswith("job-tnfr1-")]
    assert len(tfr1_dispatched) == 2, f"Expected TFR1 capped at 2 slots, got {tfr1_dispatched}"
    assert len(tnfr1_dispatched) == 2, f"Expected all fast TNFR1 jobs dispatched, got {tnfr1_dispatched}"


def test_p0_parent_selection_prefers_verified_5seed_and_rotates_top3(tmp_path: Path) -> None:
    store = FlywheelStore(tmp_path / "runs/_flywheel/flywheel.sqlite")
    seq0, cif_path, pae_path = _seed_vhh_target(store, tmp_path, "TL1A", target_len=40)
    store.create_arm("arm-seed", target_id="TL1A", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})

    rel_cif = str(cif_path.relative_to(tmp_path))
    rel_pae = str(pae_path.relative_to(tmp_path))

    # 1-seed lucky spike at 0.78 (must NOT outrank verified 5-seed elites!)
    spike_seq = seq0[:-1] + ("A" if seq0[-1] != "A" else "G")
    store.record_candidate("c-spike", target_id="TL1A", arm_id="arm-seed", parent_backbone_id="b0", sequence=spike_seq, t0_pass=True, cif_relpath=rel_cif, pae_u8_relpath=rel_pae)
    store.record_prediction("p-spike", candidate_id="c-spike", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.78)

    # Three distinct verified 5-seed elites (0.73, 0.70, 0.68) plus a duplicate sequence alias of #1
    aa_alts = ["A", "V", "L"]
    for idx, (cid, floor_val) in enumerate([("c-v5-1", 0.73), ("c-v5-2", 0.70), ("c-v5-3", 0.68)]):
        s_mut = seq0[:100] + aa_alts[idx] + seq0[101:]
        store.record_candidate(cid, target_id="TL1A", arm_id="arm-seed", parent_backbone_id=f"b{idx+1}", sequence=s_mut, t0_pass=True, cif_relpath=rel_cif, pae_u8_relpath=rel_pae)
        for seed in (42, 43, 44, 45, 46):
            store.record_prediction(f"p-{cid}-{seed}", candidate_id=cid, protocol_digest="d", seed=seed, tier="T2", ipsae_min=floor_val + 0.002 * (seed - 42))
    # Duplicate alias of c-v5-1 with identical sequence
    dup_seq = seq0[:100] + aa_alts[0] + seq0[101:]
    store.record_candidate("c-v5-1-dup", target_id="TL1A", arm_id="arm-seed", parent_backbone_id="b1", sequence=dup_seq, t0_pass=True, cif_relpath=rel_cif, pae_u8_relpath=rel_pae)
    for seed in (42, 43, 44, 45, 46):
        store.record_prediction(f"p-dup-{seed}", candidate_id="c-v5-1-dup", protocol_digest="d", seed=seed, tier="T2", ipsae_min=0.73)

    ranked = store.top_candidates("TL1A", limit=10, prefer_verified_5seed=True)
    assert ranked[0]["candidate_id"] in {"c-v5-1", "c-v5-1-dup"}
    assert ranked[-1]["candidate_id"] == "c-spike"

    gen = DualEngineWorkGenerator(tmp_path)
    picked_ids = []
    for r in (0, 1, 2):
        sel = gen._select_parent_candidate(store, "TL1A", arm_id="arm-rotate", round_idx=r, recipe={}, require_cif=True)
        assert sel is not None
        picked_ids.append(sel[0]["candidate_id"])
    assert "c-spike" not in picked_ids
    # All 3 rounds pick distinct sequences (no duplicate alias trap)
    assert len(set(picked_ids)) == 3


def test_p0_point_polish_locks_vhh_framework_and_uses_pae_sites(tmp_path: Path) -> None:
    store = FlywheelStore(tmp_path / "runs/_flywheel/flywheel.sqlite")
    seq0, cif_path, pae_path = _seed_vhh_target(store, tmp_path, "EGFR", target_len=40)
    store.create_arm("arm-seed", target_id="EGFR", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})
    store.create_arm("arm-polish", target_id="EGFR", epitope_id="E1", engine_mode="POINT_POLISH", recipe={"max_variants": 8})

    rel_cif = str(cif_path.relative_to(tmp_path))
    rel_pae = str(pae_path.relative_to(tmp_path))
    store.record_candidate("c-egfr-v5", target_id="EGFR", arm_id="arm-seed", parent_backbone_id="b1", sequence=seq0, t0_pass=True, cif_relpath=rel_cif, pae_u8_relpath=rel_pae)
    for seed in (42, 43, 44, 45, 46):
        store.record_prediction(f"p-e-{seed}", candidate_id="c-egfr-v5", protocol_digest="d", seed=seed, tier="T2", ipsae_min=0.58)

    gen = DualEngineWorkGenerator(tmp_path)
    arm = store.query_all("SELECT * FROM arms WHERE arm_id='arm-polish'")[0]
    batch = gen.produce_next_batch(arm, store)
    assert batch is not None and batch["kind"] == "ESMFOLD2_SCORE"
    cands = batch["candidates"]
    assert len(cands) >= 4

    cdr_set = set(resolve_vhh_cdr_positions(seq0))
    mutated_positions: set[int] = set()
    for c in cands:
        mseq = c["sequence"]
        assert len(mseq) == len(seq0)
        diffs = [i + 1 for i, (a, b) in enumerate(zip(seq0, mseq)) if a != b]
        assert diffs, "PointPolish variant must mutate at least 1 site"
        assert all(pos in cdr_set for pos in diffs), f"VHH FR mutation detected at {diffs} (CDR={sorted(cdr_set)})"
        mutated_positions.update(diffs)
    # Must prioritize the high-PAE CDR-H3 positions we planted (99..106)
    assert any(98 <= p <= 108 for p in mutated_positions), f"Expected PAE-guided CDR-H3 hits, got {sorted(mutated_positions)}"


def test_p0_local_cdr_evolve_respects_stagnant_limit_2() -> None:
    parents = [{"candidate_id": "p0", "sequence": "AAA", "ipsae_min": 0.50}]
    stagnant_vars = [{"candidate_id": "v1", "sequence": "AAB", "ipsae_min": 0.502}]
    d1 = advance_evolution_round(parents, stagnant_vars, round_idx=1, max_rounds=4, noise_band=0.008, stagnant_rounds=0, stagnant_limit=2)
    assert d1["early_stop"] is False and d1["stagnant_rounds"] == 1
    d2 = advance_evolution_round(parents, stagnant_vars, round_idx=2, max_rounds=4, noise_band=0.008, stagnant_rounds=d1["stagnant_rounds"], stagnant_limit=2)
    assert d2["early_stop"] is True and d2["stop_reason"] == "BELOW_NOISE_BAND_HANDOFF_PARTIAL_DIFFUSION" and d2["stagnant_rounds"] == 2
    better_vars = [{"candidate_id": "v2", "sequence": "AAC", "ipsae_min": 0.53}]
    d_imp = advance_evolution_round(parents, better_vars, round_idx=2, max_rounds=4, noise_band=0.008, stagnant_rounds=1, stagnant_limit=2)
    assert d_imp["early_stop"] is False and d_imp["stagnant_rounds"] == 0


def test_p1_egfr_denovo_crop_hotspots_and_bindcraft2_ppiflow_stage_settle(tmp_path: Path) -> None:
    store = FlywheelStore(tmp_path / "runs/_flywheel/flywheel.sqlite")
    seq0, cif_path, pae_path = _seed_vhh_target(store, tmp_path, "EGFR", target_len=520)
    store.create_arm("arm-egfr", target_id="EGFR", epitope_id="E1", engine_mode="BREADTH_DE_NOVO", recipe={})

    # Copy real VHH frameworks so staging finds them
    repo_root = Path(__file__).resolve().parents[1]
    real_fw_dir = repo_root / "configs/frameworks/vhh"
    dst_fw_dir = tmp_path / "configs/frameworks/vhh"
    dst_fw_dir.mkdir(parents=True, exist_ok=True)
    for fp in real_fw_dir.glob("*.pdb"):
        (dst_fw_dir / fp.name).write_bytes(fp.read_bytes())
    # Copy remote_runner.py into tmp_path
    rr_src = repo_root / "src/science/generators/remote_runner.py"
    rr_dst = tmp_path / "src/science/generators/remote_runner.py"
    rr_dst.parent.mkdir(parents=True, exist_ok=True)
    rr_dst.write_bytes(rr_src.read_bytes())

    rel_cif = str(cif_path.relative_to(tmp_path))
    store.record_candidate("c-e1", target_id="EGFR", arm_id="arm-egfr", parent_backbone_id="b0", sequence=seq0, t0_pass=True, cif_relpath=rel_cif)
    store.record_prediction("p-e1", candidate_id="c-e1", protocol_digest="d", seed=42, tier="T2", ipsae_min=0.58)

    backend = ClusterComputeBackend(tmp_path, store)
    env_stub = {"python_bin": "/opt/bin/python", "source": "/opt/src", "weights": "/opt/weights", "source_commit": "abc123"}

    # 1) RFD4 De Novo on 520-aa EGFR crops to <= 320 aa and maps Domain III curated hotspots
    rfd_dir = tmp_path / "stage_rfd4"
    rfd_dir.mkdir()
    _, rfd_meta = backend._stage_rfd4_denovo(
        {"job_id": "j-rfd", "target_id": "EGFR", "arm_id": "arm-egfr"},
        {"kind": "RFD4_DENOVO_GEN", "count": 2, "seed": 101},
        rfd_dir,
        env_meta_override=env_stub,
    )
    assert rfd_meta["mapped_hotspots"], "EGFR curated hotspots must map cleanly into cropped RFD4 target"
    st_rfd = gemmi.read_structure(str(rfd_dir / "rfd4_target.pdb"))
    total_rfd_res = sum(len([r for r in ch if r.find_atom("CA", "*")]) for ch in st_rfd[0])
    assert total_rfd_res <= 340, f"Oversized EGFR target was not cropped (got {total_rfd_res} aa)"

    # 2) BindCraft2 stage + synthetic settlement -> produces ESMFOLD2_SCORE + companion PROTEINMPNN_DESIGN
    assert _KIND_TO_HUB_ENV["BINDCRAFT2_GEN"] == "protein.bindcraft2.v1"
    assert _KIND_TO_HUB_ENV["PPIFLOW_GEN"] == "protein.ppiflow.v1"

    bc_dir = tmp_path / "stage_bc2"
    bc_dir.mkdir()
    bc_cmd, bc_meta = backend._stage_bindcraft2(
        {"job_id": "j-bc2", "target_id": "EGFR", "arm_id": "arm-egfr"},
        {"kind": "BINDCRAFT2_GEN", "count": 2, "seed": 202},
        bc_dir,
        env_meta_override=env_stub,
    )
    assert "generator_runner.py" in bc_cmd and (bc_dir / "bindcraft2_target.pdb").is_file()

    # Synthetic BindCraft2 extracted output
    bc_ext = tmp_path / "extract_bc2"
    (bc_ext / "output").mkdir(parents=True)
    # Build CIF with chain A (cropped target matching bindcraft2_target_map) + chain B (novel valid VHH sequence)
    bc_st = gemmi.read_structure(str(bc_dir / "bindcraft2_target.pdb"))
    novel_vhh = seq0[:100] + ("W" if seq0[100] != "W" else "Y") + seq0[101:]
    _, dummy_cif = _make_dummy_complex_cif(tmp_path / "dummy_vhh.cif", target_len=5, binder_seq=novel_vhh)
    b_ch = gemmi.read_structure(str(dummy_cif))[0].find_chain("B").clone()
    bc_st[0].add_chain(b_ch)
    bc_st.make_mmcif_document().write_file(str(bc_ext / "output/backbone_000.cif"))
    bc_exec = {"wall_time_sec": 12.0, "peak_job_memory_mb": 9000, "spec": {"molecule_type": "VHH", "bindcraft2_target_map": bc_meta["bindcraft2_target_map"]}}
    bc_payload = {"kind": "BINDCRAFT2_GEN", "meta": bc_meta}
    bc_res = backend._settle_extracted_outputs(
        {"job_id": "j-bc2", "target_id": "EGFR", "arm_id": "arm-egfr", "payload_json": json.dumps(bc_payload)},
        bc_exec,
        bc_ext,
        bc_payload,
    )
    next_kinds = [nj["kind"] for nj in bc_res["next_jobs"]]
    assert "ESMFOLD2_SCORE" in next_kinds and "PROTEINMPNN_DESIGN" in next_kinds

    # 3) PPIFlow stage + synthetic settlement -> produces PROTEINMPNN_DESIGN
    pp_dir = tmp_path / "stage_ppiflow"
    pp_dir.mkdir()
    pp_cmd, pp_meta = backend._stage_ppiflow(
        {"job_id": "j-ppi", "target_id": "EGFR", "arm_id": "arm-egfr"},
        {"kind": "PPIFLOW_GEN", "count": 2, "seed": 303},
        pp_dir,
        env_meta_override=env_stub,
    )
    assert "generator_runner.py" in pp_cmd and (pp_dir / "ppiflow_target.pdb").is_file()
    pp_spec = json.loads((pp_dir / "generator_spec.json").read_text())
    assert pp_spec["mode"] == "nanobody" and pp_spec["config_name"] == "inference_nanobody.yaml"

    pp_ext = tmp_path / "extract_ppi"
    (pp_ext / "output").mkdir(parents=True)
    pp_st = gemmi.read_structure(str(pp_dir / "ppiflow_target.pdb"))
    vhh_ch = gemmi.read_structure(str(dummy_cif))[0].find_chain("B").clone()
    vhh_ch.name = "A"
    # PPIFlow nanobody outputs annotate generated CDR residues with B-factor 2.0 on CA
    cdr_set = set(resolve_vhh_cdr_positions(novel_vhh))
    for i1, res in enumerate(vhh_ch, 1):
        for atom in res:
            atom.b_iso = 2.0 if i1 in cdr_set else 1.0
    pp_st[0].add_chain(vhh_ch)
    pp_st.write_pdb(str(pp_ext / "output/backbone_000.pdb"))
    pp_exec = {"wall_time_sec": 35.0, "peak_job_memory_mb": 8500, "spec": pp_spec}
    pp_payload = {"kind": "PPIFLOW_GEN", "meta": pp_meta}
    pp_res = backend._settle_extracted_outputs(
        {"job_id": "j-ppi", "target_id": "EGFR", "arm_id": "arm-egfr", "payload_json": json.dumps(pp_payload)},
        pp_exec,
        pp_ext,
        pp_payload,
    )
    assert [nj["kind"] for nj in pp_res["next_jobs"]] == ["PROTEINMPNN_DESIGN"]


def test_p1_director_brief_advertises_ready_bindcraft2_ppiflow_and_verified_floor(tmp_path: Path) -> None:
    store = FlywheelStore(tmp_path / "runs/_flywheel/flywheel.sqlite")
    mem = MemoryStore(tmp_path / "runs/_flywheel/memory.sqlite")
    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="s", shared_dir=str(tmp_path), ctrl_ipsae_min=0.1489)
    store.create_arm("arm-tfr1", target_id="TFR1", epitope_id="E1", engine_mode="POINT_POLISH", recipe={})
    # Stale partial arm floor (0.5723) vs real verified 5-seed floor (0.5045)
    store.update_arm("arm-tfr1", best_floor_score=0.5723, best_single_score=0.6207)
    store.record_candidate("c-v5", target_id="TFR1", arm_id="arm-tfr1", parent_backbone_id="b0", sequence="A" * 120, t0_pass=True)
    for seed, val in [(42, 0.5045), (43, 0.53), (44, 0.54), (45, 0.55), (46, 0.56)]:
        store.record_prediction(f"p-{seed}", candidate_id="c-v5", protocol_digest="d", seed=seed, tier="T2", ipsae_min=val)

    fb = compute_director_rsi_feedback(store, mem)
    tfr1_stat = next(x for x in fb["target_stats"] if x["target_id"] == "TFR1")
    assert abs(tfr1_stat["best_floor"] - 0.5045) < 1e-4
    assert tfr1_stat["n_5seed_clusters"] == 1

    gate = evaluate_wake_gate(tmp_path, store, mem, free_gpus=4)
    with patch(
        "src.director.autopilot.probe_ready_envs",
        return_value=["protein.bindcraft2.v1", "protein.esmfold2.v1", "protein.mpnn.v1", "protein.ppiflow.v1", "protein.rfd4.v1"],
    ):
        brief = build_delta_brief(tmp_path, store, mem, gate)
    assert "`BINDCRAFT2_DESIGN`" in brief
    assert "`PPIFLOW_GEN`" in brief
    assert "floor=0.5045" in brief
    assert "5s簇=1" in brief

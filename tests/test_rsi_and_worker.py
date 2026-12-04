"""Tests for MAP-Elites seed import, multi-metric L3a/L3b RSI, immutable referee guard, and zero-legacy AST boundary."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess

import numpy as np

from src.core import FlywheelStore
from src.memory import MemoryStore, bootstrap_protein_memory
from src.rsi import (
    calibrate_vram_budgets,
    detect_and_retire_converged_arms,
    evaluate_pareto_ab,
    run_online_rsi_cycle,
    run_sandboxed_rsi_experiment,
)
from src.science.scoring.diagnostics import quantize_pae_u8
from src.worker import DualEngineWorkGenerator
from tests.test_phase1_refinement import _make_dummy_complex_cif


def test_zero_legacy_orchestration_imports_across_entire_src():
    """Architecture boundary check: no module under src/ may import deleted v7 orchestration/agent_runtime/flywheel."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    forbidden = ("src.orchestration", "src.agent_runtime", "src.flywheel", "src.llm_gateway", "src.common", "src.environment")
    violations: list[str] = []
    for py in sorted(src_root.rglob("*.py")):
        if "node_modules" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(forbidden):
                violations.append(f"{py.relative_to(src_root)} -> {node.module}")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(forbidden):
                        violations.append(f"{py.relative_to(src_root)} -> {a.name}")
    assert violations == []


def test_import_seed_catalog_map_elites_and_auto_cdr_parent(tmp_path: Path):
    vhh_a = (
        "EVQLLESGGGLVQPGGSLRLSCAASGSIGSSIGFSWWRQAPGKGREWVSTILLGTGQTKYADSVKGRFTIS"
        "RDNSKNTLYLQMNSLRAEDTAVYYCAAWRVKRVSLSGSGNYRLKLEATWGQGTLVTVSS"
    )
    vhh_b = (
        "EVQLLESGGGLVQPGGSLRLSCAASGSLESFTNMAWYRQAPGKGREKVSLIVVGSGQTSYADSVKGRFTIS"
        "RDNSKNTLYLQMNSLRAEDTAVYYCAAEYVKRIGVGGRPQFYYTWGQGTLVTVSS"
    )
    _, cif_p = _make_dummy_complex_cif(tmp_path / "seed_a.cif", target_len=12, binder_seq=vhh_a, shift_x=4.5)
    n_tot = 12 + len(vhh_a)
    pae_p = tmp_path / "seed_a_pae_u8.npz"
    quantize_pae_u8(np.full((n_tot, n_tot), 8.5, dtype=np.float32), np.full(n_tot, 82.0, dtype=np.float32), pae_p)

    csv_p = tmp_path / "seeds.csv"
    csv_p.write_text(
        "target_id,seed_id,cluster_id,init_ipsae_mean,init_ipsae_worst,verified_seeds,cif_relpath,pae_u8_relpath,sequence\n"
        f"EGFR,EGFR-seed-01,EGFR-C01,0.5200,0.5100,42,{cif_p},{pae_p},{vhh_a}\n"
        f"EGFR,EGFR-seed-dup,EGFR-C01,0.5200,0.5100,42,{cif_p},{pae_p},{vhh_a}\n"
        f"EGFR,EGFR-seed-02,EGFR-C02,,,,,,{vhh_b}\n",
        encoding="utf-8",
    )

    store = FlywheelStore(tmp_path / "fw.sqlite")
    res = store.import_seed_catalog(csv_p, shared_root=tmp_path / "shared", enqueue_unscored=True, batch_size=4)
    assert res["candidates"] == 2 and res["duplicates_skipped"] == 1 and res["baseline_jobs_queued"] == 1

    elites = store.map_elites_grid("EGFR")
    assert len(elites) == 1 and elites[0]["candidate_id"] == "EGFR-seed-01" and elites[0]["ctrl_ratio"] is not None

    # CDR_EVOLUTION alias & auto-parent resolution without parent_candidate_id in recipe
    store.create_arm(
        "EGFR-cdr-auto",
        target_id="EGFR",
        epitope_id="E1",
        engine_mode="CDR_EVOLUTION",
        recipe={"n_sites": 6, "n_targeted": 3, "n_explore": 1, "min_ipsae": 0.35, "max_ipsae": 0.65},
    )
    gen = DualEngineWorkGenerator(project_root=tmp_path)
    batch = gen.produce_next_batch(store.query_all("SELECT * FROM arms WHERE arm_id='EGFR-cdr-auto'")[0], store)
    assert batch is not None and batch["parent_records"][0]["candidate_id"] == "EGFR-seed-01"


def test_l3a_vram_calibration_convergence_and_horon_ace_feedback(tmp_path: Path):
    store = FlywheelStore(tmp_path / "fw.sqlite")
    mem = MemoryStore(tmp_path / "memory.sqlite")
    bootstrap_protein_memory(mem)

    store.upsert_target("TL1A", molecule_type="minibinder", len_min=40, len_max=100, construct_sha256="x", shared_dir=str(tmp_path), ctrl_ipsae_min=0.52, calibrated_vram_gb=20.0)
    store.create_arm("TL1A-partial-v8", target_id="TL1A", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    for idx in range(3):
        cid = f"TL1A-c{idx}"
        store.record_candidate(cid, target_id="TL1A", arm_id="TL1A-partial-v8", parent_backbone_id=cid, sequence="A" * 60, t0_pass=True)
        store.record_prediction(f"p{idx}", candidate_id=cid, protocol_digest="proto", seed=42, tier="T2", ipsae_min=0.60, peak_vram_mb=15500.0, inference_sec=20.0)

    vram_changes = calibrate_vram_budgets(store)
    assert len(vram_changes) == 1 and vram_changes[0]["after_gb"] == 17.0

    # Target proven on 24 GB GPU (23.24 GB peak) must be capped at 22.5 GB, never overshooting 24 GB
    store.upsert_target("TFR1", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x2", shared_dir=str(tmp_path), ctrl_ipsae_min=0.15, calibrated_vram_gb=20.0)
    store.create_arm("TFR1-arm", target_id="TFR1", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    for idx in range(3):
        cid = f"TFR1-c{idx}"
        store.record_candidate(cid, target_id="TFR1", arm_id="TFR1-arm", parent_backbone_id=cid, sequence="A" * 115, t0_pass=True)
        store.record_prediction(f"pt{idx}", candidate_id=cid, protocol_digest="proto", seed=42, tier="T2", ipsae_min=0.40, peak_vram_mb=23800.0, inference_sec=40.0)
    # Genuinely >24 GB target (27.34 GB peak on 80 GB card) stays uncapped -> 29.0 GB
    store.upsert_target("MEGA", molecule_type="VHH", len_min=100, len_max=150, construct_sha256="x3", shared_dir=str(tmp_path), ctrl_ipsae_min=0.20, calibrated_vram_gb=25.0)
    store.create_arm("MEGA-arm", target_id="MEGA", epitope_id="E1", engine_mode="PARTIAL_DIFFUSION", recipe={})
    for idx in range(3):
        cid = f"MEGA-c{idx}"
        store.record_candidate(cid, target_id="MEGA", arm_id="MEGA-arm", parent_backbone_id=cid, sequence="A" * 115, t0_pass=True)
        store.record_prediction(f"pm{idx}", candidate_id=cid, protocol_digest="proto", seed=42, tier="T2", ipsae_min=0.40, peak_vram_mb=28000.0, inference_sec=50.0)
    vram_changes2 = {c["target_id"]: c["after_gb"] for c in calibrate_vram_budgets(store)}
    assert vram_changes2["TFR1"] == 22.5
    assert vram_changes2["MEGA"] == 29.0

    # Two rounds with delta <= 0.008 -> arm converges & feeds Horon recipe fail counter
    store.update_arm("TL1A-partial-v8", round_idx=1, best_floor_score=0.600)
    assert detect_and_retire_converged_arms(store, memory_store=mem) == []
    store.update_arm("TL1A-partial-v8", round_idx=2, best_floor_score=0.604)
    assert detect_and_retire_converged_arms(store, memory_store=mem) == []
    store.update_arm("TL1A-partial-v8", round_idx=3, best_floor_score=0.605)
    retired = detect_and_retire_converged_arms(store, memory_store=mem)
    assert retired == ["TL1A-partial-v8"]

    cycle = run_online_rsi_cycle(store, root_dir=tmp_path, memory_store=mem)
    assert cycle["telemetry_snap_id"] >= 1
    assert cycle["memory_stats"]["active_guards"] == 3


def test_l3b_sandbox_blocks_immutable_referee_and_verifies_pareto_ab(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "src/science/scoring").mkdir(parents=True)
    (repo / "src/science/scoring/metrics.py").write_text("def score(): return 0.5\n", encoding="utf-8")
    (repo / "mod.py").write_text("def val(): return 1\n", encoding="utf-8")
    (repo / "test_mod.py").write_text("from mod import val\ndef test_val(): assert val() == 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    store = FlywheelStore(tmp_path / "fw.sqlite")
    mem = MemoryStore(tmp_path / "mem.sqlite")

    # 1. Tampering with immutable referee metrics.py must be rejected immediately
    bad = run_sandboxed_rsi_experiment(
        repo,
        store,
        patch_fn=lambda wt: (wt / "src/science/scoring/metrics.py").write_text("def score(): return 1.0\n") or {"edit": "cheat"},
        pytest_targets=["test_mod.py"],
        ab_eval_fn=lambda _wt: {"passed": True},
        trigger_metric="ipsae_min",
        sandbox_parent=tmp_path / "sb",
        memory_store=mem,
    )
    assert bad["verification_status"] == "ROLLED_BACK"
    assert bad["failed_gate"] == "IMMUTABLE_REFEREE_VIOLATION"

    # 2. Clean non-referee patch passing Gate A + Pareto Gate B succeeds & logs Horon principle
    ab_ok = evaluate_pareto_ab({"ipsae_min": 0.55, "wall_sec": 120.0}, {"ipsae_min": 0.57, "wall_sec": 100.0})
    assert ab_ok["passed"] is True
    ab_reg = evaluate_pareto_ab({"ipsae_min": 0.55, "wall_sec": 120.0}, {"ipsae_min": 0.50, "wall_sec": 90.0})
    assert ab_reg["passed"] is False

    good = run_sandboxed_rsi_experiment(
        repo,
        store,
        patch_fn=lambda wt: (wt / "mod.py").write_text("def val(): return 1 + 0\n") or {"edit": "safe"},
        pytest_targets=["test_mod.py"],
        ab_eval_fn=lambda _wt: ab_ok,
        trigger_metric="wall_sec",
        sandbox_parent=tmp_path / "sb",
        memory_store=mem,
    )
    assert good["verification_status"] == "AB_PASSED"
    assert not list((tmp_path / "sb").glob("rsi-*"))
    assert any(c["name"].startswith("rsi_win_wall_sec_") for c in mem.list_concepts())

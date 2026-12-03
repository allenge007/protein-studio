"""Idempotent bootstrap of high-signal protein-design Horon guards, sensors, recipes, and principles."""
from __future__ import annotations

from typing import Any

from .store import MemoryStore


def bootstrap_protein_memory(store: MemoryStore) -> dict[str, Any]:
    """Seed initial empirically verified Horon concepts, circuits, and co-reading edges."""
    created = 0

    # 1. Sensor + Guard: Immutable Evaluation Referee protection
    store.upsert_concept(
        "sensor_manual_referee_unlock",
        kind="guardrail",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="仅在人类明确授权修改锁定评测裁判文件时点亮",
        content="人类显式批准修改评测裁判的一次性开关，默认保持关闭。",
        tags=["boot", "referee", "safety"],
    )
    store.upsert_concept(
        "guard_eval_protocol_immutable",
        kind="guardrail",
        role="guard",
        activation_type="AND",
        when_to_read="任何尝试编辑 esmfold2_runner.py、metrics.py 或 submit_gate.py 的操作前必读",
        content=(
            "【硬红线拦截】严禁自主 RSI 或日常调优修改锁定评测裁判（esmfold2_runner.py / metrics.py / submit_gate.py）。"
            "仅允许修改生成/精修配方（src/science/generators/、src/worker/、src/rsi/、configs/engines.yaml）。"
        ),
        tags=["boot", "referee", "rsi"],
        evidence={"source": "evaluation_protocol.md"},
    )
    store.upsert_tool_guard(
        "guard_eval_protocol_immutable",
        tool="edit|write|edit_file|write_file|rsi_sandbox_eval",
        args_pattern=r"esmfold2_runner\.py|scoring/metrics\.py|submit_gate\.py",
        action="block",
    )
    store.add_inhibition("guard_eval_protocol_immutable", "sensor_manual_referee_unlock")
    created += 2

    # 2. Sensor + Guard: TFR1 dimer OOM protection
    store.upsert_concept(
        "sensor_tfr1_offload_confirmed",
        kind="guardrail",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="确认 TFR1 批次显存预算 >= 21.5G 且启用了官方显存卸载参数时点亮",
        content="已验证 TFR1 二聚体（1467 aa）具备 esmc_offload + triangle_early_release + lm_pair_offload 与 >=21.5G 显存。",
        target_id="TFR1",
        tags=["tfr1", "oom", "vram"],
    )
    store.upsert_sensor_hook(
        "sensor_tfr1_offload_confirmed",
        event_type="tool_call",
        tool="submit_batch",
        match_pattern=r'"esmc_offload"\s*:\s*true|"requested_vram_gb"\s*:\s*(?:2[1-9]|[3-9]\d)',
    )
    store.upsert_concept(
        "guard_tfr1_oom_offload",
        kind="guardrail",
        role="guard",
        activation_type="AND",
        target_id="TFR1",
        when_to_read="给 TFR1 二聚体提交 ESMFold2 预测或排查 TFR1 OOM 失败时阅读",
        content=(
            "【TFR1 显存硬护栏】TFR1 同源二聚体全长 1467 aa，官方 fp32 预测必须启用 "
            "esmc_offload + triangle_early_release + lm_pair_offload，且申请显存 >= 21.5 GB；严禁截断链或删减二聚体掩盖 OOM。"
        ),
        tags=["boot", "tfr1", "oom", "vram"],
        evidence={"observed_peak_gb": 20.0, "safe_request_gb": 21.5},
    )
    store.upsert_tool_guard(
        "guard_tfr1_oom_offload",
        tool="submit_batch",
        args_pattern=r'"target_id"\s*:\s*"TFR1"',
        action="block",
    )
    store.add_inhibition("guard_tfr1_oom_offload", "sensor_tfr1_offload_confirmed")
    created += 2

    # 3. Warning Guard: No uncalibrated proxy pruning
    store.upsert_concept(
        "guard_no_blind_proxy_drop",
        kind="guardrail",
        role="guard",
        activation_type="AND",
        when_to_read="开新探索臂、配置 MPNN 采样数或调整筛选漏斗阈值时阅读",
        content=(
            "【实证提醒】同一骨架不同 MPNN 序列官方分差可达 0.16，且 bf16 粗筛分/MPNN NLL 与官方 fp32 几乎不相关。"
            "新骨架必须 6–9 条 MPNN 成组评测，禁止用未校准代理分提前剪枝。"
        ),
        tags=["boot", "funnel", "mpnn"],
        evidence={"observed_intra_backbone_spread": 0.16},
    )
    store.upsert_tool_guard(
        "guard_no_blind_proxy_drop",
        tool="open_or_update_arm",
        args_pattern=r'"mpnn_count"\s*:\s*[12]\b|"max_per_backbone"\s*:\s*1\b',
        action="warn",
    )
    created += 1

    # 4. Core Scientific Principles & Recipes (Plain Concepts with rich when_to_read blurbs)
    store.upsert_concept(
        "recipe_rfd4_partial_diffusion",
        kind="recipe",
        role="plain",
        when_to_read="当 IL7RA、GLP1R、TNFR1、EGFR 等高分赛道逼近天花板、需要突破局部序列极限时阅读",
        content=(
            "主轨精修配方：始终取上一轮最优骨架经 ESMFold2 重折叠后的真实复合物 CIF，以极小步长 t=0.03/0.05 "
            "做 RFD4 Partial Diffusion（VHH 锁死 FR1-FR4 与二硫键），每骨架采样 6–9 条 MPNN 整组送官方 fp32 seed=42，"
            "Top 补跑 5-seed 看 floor 增益（预期 +0.02~+0.05）。"
        ),
        tags=["boot", "partial_diffusion", "rfd4", "refinement"],
        evidence={"expected_delta_ipsae": 0.03, "t_steps": [0.03, 0.05]},
    )
    store.upsert_concept(
        "recipe_local_cdr_evolve",
        kind="recipe",
        role="plain",
        when_to_read="当 VHH 粗骨架主体接触正确但局部界面 PAE 偏高（0.35 <= ipsae_min < 0.65）且已有量化 PAE 时阅读",
        content=(
            "辅轨精修配方：自动锁定 FR、全部 Cys 及强锚点（重原子距 <4.0A 且 PAE <5.0A 且 pLDDT>=85），"
            "在暴露 CDR 中选 6 个薄弱位点，每轮生成 3 定向 + 1 随机探索变体，同口径评估并与父本竞争留 Top-2（最多 3 轮）；"
            "若单轮增益 <0.008 立即熔断切回 RFD4 Partial Diffusion。"
        ),
        tags=["local_cdr_evolve", "vhh", "refinement", "pae"],
        evidence={"eligible_range": [0.35, 0.65], "early_stop_noise_band": 0.008},
    )
    store.upsert_concept(
        "principle_noise_band_5seed",
        kind="principle",
        role="plain",
        when_to_read="判断两个候选优劣、决定 Arm 是否收敛停臂或验证 RSI A/B 是否有真实提升时阅读",
        content=(
            "跨卡/跨目录复现噪声带基线为 0.008 ipSAE_min。任何版本晋级或停止判据阈值均不得低于 0.008；"
            "内部冠军换代必须满足 5-seed (42..46) worst 与 mean 同步不退步，连续 2 轮 delta_floor <= 0.008 自动判 CONVERGED。"
        ),
        tags=["boot", "rsi", "statistics", "convergence"],
        evidence={"noise_band": 0.008, "stagnant_limit": 2},
    )
    store.upsert_concept(
        "principle_failure_signatures",
        kind="failure_sig",
        role="plain",
        when_to_read="分析 0 分/低分候选诊断分布（NO_CONTACT / CLASH_LOW_CONF / UNFOLDED_DOMAIN / INTERFACE_SLIP / SEED_SPIKE）时阅读",
        content=(
            "五类故障应对：NO_CONTACT（换表位或骨架尺寸）；CLASH_LOW_CONF（立即换骨架，不做序列微调）；"
            "UNFOLDED_DOMAIN（pLDDT<72，核查 FR 锁定或降 MPNN 温度，前 4 条全军覆没自动早停）；"
            "INTERFACE_SLIP（界面漂移重叠<20%，换表位或强约束）；SEED_SPIKE（多种子极差>0.15 或 worst<0.25，移出父本池）。"
        ),
        tags=["diagnostics", "failure_sig", "director"],
        evidence={"signatures": ["NO_CONTACT", "CLASH_LOW_CONF", "UNFOLDED_DOMAIN", "INTERFACE_SLIP", "SEED_SPIKE"]},
    )
    created += 4

    # 5. Seed Horon co-reading transition links so [YOU MAY ALSO NEED] works from day 1
    for a, b, w in [
        ("recipe_rfd4_partial_diffusion", "principle_noise_band_5seed", 2.0),
        ("recipe_local_cdr_evolve", "recipe_rfd4_partial_diffusion", 2.5),
        ("recipe_local_cdr_evolve", "principle_noise_band_5seed", 2.0),
        ("guard_tfr1_oom_offload", "principle_failure_signatures", 1.5),
        ("guard_no_blind_proxy_drop", "recipe_rfd4_partial_diffusion", 2.0),
        ("principle_failure_signatures", "recipe_local_cdr_evolve", 1.5),
    ]:
        store.add_transition(a, b, weight=w)
        store.add_transition(b, a, weight=w)

    return {"seeded_concepts": created, **store.overview()}

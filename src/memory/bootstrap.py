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
        evidence={"display_title": "人工解锁裁判开关"},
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
        evidence={"display_title": "评测裁判不可篡改", "source": "evaluation_protocol.md"},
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
        evidence={"display_title": "TFR1 卸载参数已确认"},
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
        evidence={"display_title": "TFR1 防爆显存守卫", "observed_peak_gb": 20.0, "safe_request_gb": 21.5},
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
        evidence={"display_title": "禁未校准代理分剪枝", "observed_intra_backbone_spread": 0.16},
    )
    store.upsert_tool_guard(
        "guard_no_blind_proxy_drop",
        tool="open_or_update_arm",
        args_pattern=r'"mpnn_count"\s*:\s*[12]\b|"max_per_backbone"\s*:\s*1\b',
        action="warn",
    )
    created += 1

    # 4. Core Scientific Principles & Recipes (Plain Concepts with rich when_to_read blurbs + Obsidian kb_path links)
    store.upsert_concept(
        "recipe_rfd4_partial_diffusion",
        kind="recipe",
        role="plain",
        kb_path="04_models_and_recipes/RFD4_Partial_Diffusion.md",
        when_to_read="当 IL7RA、GLP1R、TNFR1、EGFR 等高分赛道逼近天花板、需要突破局部序列极限时阅读",
        content=(
            "主轨精修配方：始终取上一轮最优骨架经 ESMFold2 重折叠后的真实复合物 CIF，以极小步长 t=0.03/0.05 "
            "做 RFD4 Partial Diffusion（VHH 锁死 FR1-FR4 与二硫键），每骨架采样 6–9 条 MPNN 整组送官方 fp32 seed=42，"
            "Top 补跑 5-seed 看 floor 增益（预期 +0.02~+0.05）。"
        ),
        tags=["boot", "partial_diffusion", "rfd4", "refinement"],
        evidence={"display_title": "RFD4 局部微扰配方", "expected_delta_ipsae": 0.03, "t_steps": [0.03, 0.05]},
    )
    store.upsert_concept(
        "recipe_local_cdr_evolve",
        kind="recipe",
        role="plain",
        kb_path="04_models_and_recipes/Local_CDR_Evolve.md",
        when_to_read="当 VHH 粗骨架主体接触正确但局部界面 PAE 偏高（0.35 <= ipsae_min < 0.65）且已有量化 PAE 时阅读",
        content=(
            "辅轨精修配方：自动锁定 FR、全部 Cys 及强锚点（重原子距 <4.0A 且 PAE <5.0A 且 pLDDT>=85），"
            "在暴露 CDR 中选 6 个薄弱位点，每轮生成 3 定向 + 1 随机探索变体，同口径评估并与父本竞争留 Top-2（最多 3 轮）；"
            "若单轮增益 <0.008 立即熔断切回 RFD4 Partial Diffusion。"
        ),
        tags=["local_cdr_evolve", "vhh", "refinement", "pae"],
        evidence={"display_title": "PAE 引导 CDR 精修", "eligible_range": [0.35, 0.65], "early_stop_noise_band": 0.008},
    )
    store.upsert_concept(
        "principle_noise_band_5seed",
        kind="principle",
        role="plain",
        kb_path="03_experiments/Evaluation_and_Noise_Band.md",
        when_to_read="判断两个候选优劣、决定 Arm 是否收敛停臂或验证 RSI A/B 是否有真实提升时阅读",
        content=(
            "跨卡/跨目录复现噪声带基线为 0.008 ipSAE_min。任何版本晋级或停止判据阈值均不得低于 0.008；"
            "内部冠军换代必须满足 5-seed (42..46) worst 与 mean 同步不退步，连续 2 轮 delta_floor <= 0.008 自动判 CONVERGED。"
        ),
        tags=["boot", "rsi", "statistics", "convergence"],
        evidence={"display_title": "0.008 噪声带与 5-Seed", "noise_band": 0.008, "stagnant_limit": 2},
    )
    store.upsert_concept(
        "principle_failure_signatures",
        kind="failure_sig",
        role="plain",
        kb_path="03_experiments/Failure_Signatures_Playbook.md",
        when_to_read="分析 0 分/低分候选诊断分布（NO_CONTACT / CLASH_LOW_CONF / UNFOLDED_DOMAIN / INTERFACE_SLIP / SEED_SPIKE）时阅读",
        content=(
            "五类故障应对：NO_CONTACT（换表位或骨架尺寸）；CLASH_LOW_CONF（立即换骨架，不做序列微调）；"
            "UNFOLDED_DOMAIN（pLDDT<72，核查 FR 锁定或降 MPNN 温度，前 4 条全军覆没自动早停）；"
            "INTERFACE_SLIP（界面漂移重叠<20%，换表位或强约束）；SEED_SPIKE（多种子极差>0.15 或 worst<0.25，移出父本池）。"
        ),
        tags=["diagnostics", "failure_sig", "director"],
        evidence={"display_title": "五类失败诊断签名", "signatures": ["NO_CONTACT", "CLASH_LOW_CONF", "UNFOLDED_DOMAIN", "INTERFACE_SLIP", "SEED_SPIKE"]},
    )
    created += 4

    # 5. Neuro-Symbolic RSI Policy Circuits (Sensor -> Trigger effectors driving adaptive strategy)
    store.upsert_concept(
        "sensor_eval_backlog",
        kind="principle",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="当 ESMFold2 官方裁判排队数显著高于生成排队数（eval_backlog_high）时点亮",
        content="检测到官方评价队列积压过重，应暂缓新增生成批次并优先清空评价槽位。",
        tags=["rsi", "scheduler", "ratio"],
        evidence={"display_title": "裁判队列积压信号"},
    )
    store.upsert_sensor_hook(
        "sensor_eval_backlog",
        event_type="rsi_tick",
        match_pattern=r"eval_backlog_high",
    )
    store.upsert_concept(
        "trigger_rebalance_eval_priority",
        kind="recipe",
        role="trigger",
        activation_type="AND",
        when_to_read="评价队列积压时自动温和下调生成占槽比例（可随时在 Review 队列回滚）",
        content="动态下调 gen_eval_slot_ratio (-0.10，下限 0.20)，优先派发 ESMFold2 官方裁判清空未评积压。",
        tags=["rsi", "trigger", "scheduler"],
        evidence={"display_title": "积压自动降生成占比"},
    )
    store.upsert_policy_trigger(
        "trigger_rebalance_eval_priority",
        action_type="ADJUST_GEN_EVAL_RATIO",
        action_payload={"delta_gen_ratio": -0.10, "min_ratio": 0.20, "max_ratio": 0.70},
        cooldown_hours=1.0,
        requires_approval=False,
    )
    store.add_compose_member("trigger_rebalance_eval_priority", "sensor_eval_backlog", order_index=1)

    store.upsert_concept(
        "sensor_gen_starvation",
        kind="principle",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="当官方评价队列接近见底且存在活跃生成臂（gen_starvation）时点亮",
        content="检测到待评候选不足、评价端即将饥饿，应提升生成槽位配比补充新骨架/序列。",
        tags=["rsi", "scheduler", "ratio"],
        evidence={"display_title": "生成补给饥饿信号"},
    )
    store.upsert_sensor_hook(
        "sensor_gen_starvation",
        event_type="rsi_tick",
        match_pattern=r"gen_starvation",
    )
    store.upsert_concept(
        "trigger_rebalance_gen_priority",
        kind="recipe",
        role="trigger",
        activation_type="AND",
        when_to_read="生成侧补给不足时自动温和提高生成占槽比例",
        content="动态提高 gen_eval_slot_ratio (+0.10，上限 0.70)，加速 RFD4/BindCraft2/PPIFlow 产出新候选。",
        tags=["rsi", "trigger", "scheduler"],
        evidence={"display_title": "饥饿自动提生成占比"},
    )
    store.upsert_policy_trigger(
        "trigger_rebalance_gen_priority",
        action_type="ADJUST_GEN_EVAL_RATIO",
        action_payload={"delta_gen_ratio": 0.10, "min_ratio": 0.20, "max_ratio": 0.70},
        cooldown_hours=1.0,
        requires_approval=False,
    )
    store.add_compose_member("trigger_rebalance_gen_priority", "sensor_gen_starvation", order_index=1)

    store.upsert_concept(
        "sensor_target_ceiling_hit",
        kind="principle",
        role="sensor",
        lifespan="session",
        is_active=0,
        when_to_read="当某靶点主力精修臂连续 2 轮进入 0.008 噪声带停滞（CONVERGED/CEILING）时点亮",
        content="当前生成/精修引擎在该靶点已逼近局部天花板，应考虑切换备选生成模型或探索新骨架族。",
        tags=["rsi", "stagnation", "engine_switch"],
        evidence={"display_title": "靶点撞天花板停滞"},
    )
    store.upsert_sensor_hook(
        "sensor_target_ceiling_hit",
        event_type="arm_stagnant",
        match_pattern=r"CONVERGED|CEILING",
    )
    store.upsert_concept(
        "sensor_alt_engine_active",
        kind="principle",
        role="sensor",
        lifespan="session",
        is_active=0,
        when_to_read="当系统已经为当前停滞靶点开启了 BindCraft2 或 PPIFlow 替代引擎试验臂时点亮（抑制重复提案）",
        content="替代生成引擎试验臂已在运行，暂缓再次触发模型切换议程。",
        tags=["rsi", "engine_switch"],
        evidence={"display_title": "替代引擎试验运行中"},
    )
    store.upsert_sensor_hook(
        "sensor_alt_engine_active",
        event_type="tool_call",
        tool="open_or_update_arm",
        match_pattern=r"BINDCRAFT2_DESIGN|PPIFLOW_GEN",
    )
    store.upsert_concept(
        "trigger_alt_engine_research",
        kind="recipe",
        role="trigger",
        activation_type="AND",
        kb_path="04_models_and_recipes/Multi_Engine_Selection.md",
        when_to_read="某靶点 RFD4/CDR 撞天花板且尚未尝试 BindCraft2/PPIFlow 时激发替代模型试验议程",
        content=(
            "靶点精修进入噪声带天花板：建议先用 SAG2-Wiki 检索该靶点历史复盘与模型画像，"
            "必要时补充文献调研，并开启 BindCraft2 或 PPIFlow 替代引擎对照试验臂，结论沉淀回 Obsidian Vault。"
        ),
        tags=["boot", "rsi", "trigger", "bindcraft2", "ppiflow"],
        evidence={"display_title": "激发替代模型试验"},
    )
    store.upsert_policy_trigger(
        "trigger_alt_engine_research",
        action_type="PROPOSE_ENGINE_SWITCH",
        action_payload={
            "candidate_engines": ["BINDCRAFT2_DESIGN", "PPIFLOW_GEN", "BREADTH_DE_NOVO"],
            "priority": 2.0,
            "summary": "主力精修臂撞天花板：建议检索 Wiki 并开启 BindCraft2 / PPIFlow 替代模型试验臂",
        },
        cooldown_hours=6.0,
        requires_approval=True,
    )
    store.add_compose_member("trigger_alt_engine_research", "sensor_target_ceiling_hit", order_index=1)
    store.add_inhibition("trigger_alt_engine_research", "sensor_alt_engine_active")

    store.upsert_concept(
        "sensor_failure_burst_no_contact",
        kind="failure_sig",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="当近期批次出现密集 NO_CONTACT 或 INTERFACE_SLIP 失败签名时点亮",
        content="检测到表位失联/界面漂移暴发，局部序列精修无效，需要重新评估表位热点与骨架拓扑。",
        tags=["rsi", "failure_sig", "epitope"],
        evidence={"display_title": "表位失联暴发信号"},
    )
    store.upsert_sensor_hook(
        "sensor_failure_burst_no_contact",
        event_type="failure_burst",
        match_pattern=r"NO_CONTACT|INTERFACE_SLIP",
    )
    store.upsert_concept(
        "trigger_epitope_literature_survey",
        kind="principle",
        role="trigger",
        activation_type="AND",
        kb_path="03_experiments/Failure_Signatures_Playbook.md",
        when_to_read="表位接触失败暴发时唤醒 Pi 开展靶点文献调研与表位重选",
        content="出现密集 NO_CONTACT / INTERFACE_SLIP：建议暂停序列微调，查阅靶点结构文献并更新 Vault 表位档案后换新热点探索。",
        tags=["rsi", "trigger", "literature", "epitope"],
        evidence={"display_title": "唤醒表位文献调研"},
    )
    store.upsert_policy_trigger(
        "trigger_epitope_literature_survey",
        action_type="WAKE_RESEARCH_SURVEY",
        action_payload={
            "priority": 2.2,
            "summary": "检测到密集 NO_CONTACT/INTERFACE_SLIP：唤醒文献调研与表位热点重选，并更新 Vault 靶点档案",
        },
        cooldown_hours=6.0,
        requires_approval=True,
    )
    store.add_compose_member("trigger_epitope_literature_survey", "sensor_failure_burst_no_contact", order_index=1)
    created += 9

    # 5b. RSI Efficiency & Anti-Redundancy Sensors (guide Director self-regulation instead of crude clock gates)
    store.upsert_concept(
        "sensor_exploration_redundancy",
        kind="principle",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="当 L3a RSI 检测到短命臂高频流失（<=2轮反复收敛）或同一靶点/引擎连续零增益探索时点亮",
        content=(
            "检测到探索冗余或短命臂流失：请提高新臂 max_rounds (3–5 轮) 避免频繁空置，禁止在已饱和的 "
            "(target, engine) 局部重复微调，优先切换新骨架/新表位或转向边际 ROI 更高的欠探索靶点。"
        ),
        tags=["rsi", "efficiency", "anti_churn", "director"],
        evidence={"display_title": "探索冗余与短命臂告警"},
    )
    store.upsert_sensor_hook(
        "sensor_exploration_redundancy",
        event_type="rsi_tick",
        match_pattern=r"exploration_redundancy|short_arm_churn|engine_zero_gain",
    )
    store.upsert_concept(
        "sensor_token_bloat",
        kind="principle",
        role="sensor",
        lifespan="turn",
        is_active=0,
        when_to_read="当近期 Director 单轮 Token 过高（>450k）或串行工具往返过多导致低效耗 Token 时点亮",
        content=(
            "检测到单轮推理 Token 过胖：请直接基于简报中预聚合的 7 靶点精英与 RSI 账本决策，避免重复只读探测，"
            "合并 MCP 写入在 1–3 次工具轮次内完成；无实质战略转向时直接零动作退出。"
        ),
        tags=["rsi", "efficiency", "tokens", "director"],
        evidence={"display_title": "单轮 Token 过胖告警"},
    )
    store.upsert_sensor_hook(
        "sensor_token_bloat",
        event_type="rsi_tick",
        match_pattern=r"director_token_bloat",
    )
    created += 2

    # 6. Seed Horon co-reading transition links so [YOU MAY ALSO NEED] works from day 1
    for a, b, w in [
        ("recipe_rfd4_partial_diffusion", "principle_noise_band_5seed", 2.0),
        ("recipe_local_cdr_evolve", "recipe_rfd4_partial_diffusion", 2.5),
        ("recipe_local_cdr_evolve", "principle_noise_band_5seed", 2.0),
        ("guard_tfr1_oom_offload", "principle_failure_signatures", 1.5),
        ("guard_no_blind_proxy_drop", "recipe_rfd4_partial_diffusion", 2.0),
        ("principle_failure_signatures", "recipe_local_cdr_evolve", 1.5),
        ("trigger_alt_engine_research", "recipe_rfd4_partial_diffusion", 2.0),
        ("trigger_epitope_literature_survey", "principle_failure_signatures", 2.0),
        ("sensor_exploration_redundancy", "trigger_alt_engine_research", 2.0),
        ("sensor_token_bloat", "principle_noise_band_5seed", 1.5),
    ]:
        store.add_transition(a, b, weight=w)
        store.add_transition(b, a, weight=w)

    return {"seeded_concepts": created, **store.overview()}

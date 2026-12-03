---
id: recipe-multi-engine
type: model_recipe
engines: [RFD4, LocalCDR, BindCraft2, PPIFlow, PointPolish]
tags: [engines, bandit, bindcraft2, ppiflow, rfd4, gen-eval-ratio]
status: verified
horon_refs: [trigger_alt_engine_research, recipe_rfd4_partial_diffusion, recipe_local_cdr_evolve]
---

# 多生成模型选择与动态算力配比指南

## 已接入统一注册表的 6 类引擎模式

1. **`BREADTH_DE_NOVO`**（RFD4 De Novo + 9 MPNN）：拓展全新骨架家族，抑制 MAP-Elites 单簇塌缩（单簇占比 `> 40%` 时加权）。
2. **`PARTIAL_DIFFUSION`**（[[04_models_and_recipes/RFD4_Partial_Diffusion]]）：主力天花板突破，取 refolded 复合物 CIF 以 `t=0.03/0.05` 局部微扰 + 6 MPNN。
3. **`LOCAL_CDR_EVOLVE`**（[[04_models_and_recipes/Local_CDR_Evolve]]）：中分段 VHH（`0.35–0.65`）低成本 6 位点 PAE 引导 CDR 亲和力成熟。
4. **`BINDCRAFT2_DESIGN`**（`protein.bindcraft2.v1`）：端到端可微 hallucination 设计，适合 RFD4 在平面/浅口袋表位连续撞天花板或出现 `NO_CONTACT` 时的强互补模型。
5. **`PPIFLOW_GEN`**（`protein.ppiflow.v1`）：流匹配（Flow Matching）复合物骨架生成，提供独立于扩散先验的全新拓扑多样性。
6. **`POINT_POLISH`**：高分候选（`> 0.65`）低算力单/双点精细抛光。

## 动态 Gen:Eval 配比原则

- 算力池同时承载“生成”与“官方裁判评价”，Worker 根据 `strategy_policy.gen_eval_slot_ratio` 动态分配槽位；单侧队列为空时自动让渡，避免 GPU 闲置。
- 当某靶点主力精修连续 2 轮进入 [[03_experiments/Evaluation_and_Noise_Band|0.008 噪声带]] 且尚未尝试替代模型时，Horon 策略神经元 `trigger_alt_engine_research` 会自动发出研究议程，建议开启 `BindCraft2` 或 `PPIFlow` 对照臂。

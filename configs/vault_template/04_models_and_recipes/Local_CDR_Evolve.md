---
id: recipe-local-cdr
type: model_recipe
engines: [LocalCDR]
tags: [vhh, cdr, pae, refinement]
status: verified
horon_refs: [recipe_local_cdr_evolve]
---

# PAE-Guided 6-Site Local CDR 局部进化配方

## 适用条件与熔断规则

- 仅用于具备量化 `uint8 PAE` 且处于 `0.35 <= ipsae_min < 0.65` 的未收敛 VHH 骨架。
- 自动锁死框架区、全部 Cys 及强锚点（重原子距 `< 4.0A`、PAE `< 5.0A`、`pLDDT >= 85`），在暴露 CDR 上选取 6 个高 PAE 薄弱位点生成 `3 定向 + 1 探索` 变体。
- 单轮收益低于 [[03_experiments/Evaluation_and_Noise_Band|0.008 噪声带]] 立即早停，切回 [[04_models_and_recipes/RFD4_Partial_Diffusion]] 或 [[04_models_and_recipes/Multi_Engine_Selection|替代模型]]。

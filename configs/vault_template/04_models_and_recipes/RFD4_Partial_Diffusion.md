---
id: recipe-rfd4-partial
type: model_recipe
engines: [RFD4, ProteinMPNN]
tags: [rfd4, partial-diffusion, refinement, mpnn]
status: verified
horon_refs: [recipe_rfd4_partial_diffusion, guard_no_blind_proxy_drop]
---

# RFD4 Partial Diffusion + ProteinMPNN 精修配方

## 关键实践要点

- **输入骨架**：必须取上一轮优胜序列经官方 `ESMFold2` 重折叠后的真实复合物 CIF，严禁沿用失真旧骨架。
- **步长选择**：高分候选优先 `t=0.03` 或 `t=0.05`；VHH 赛道锁死 FR1–FR4 与保守二硫键。
- **成组评价**：每个微扰骨架采样 `6–9` 条 ProteinMPNN 序列整组提交官方评测（同一骨架 MPNN 分差可达 `0.16`，禁止盲目代理剪枝）。
- 相关文档：[[04_models_and_recipes/Multi_Engine_Selection]] · [[03_experiments/Evaluation_and_Noise_Band]]。

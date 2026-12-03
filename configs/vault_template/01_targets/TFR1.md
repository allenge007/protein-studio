---
id: target-tfr1
type: target
targets: [TFR1]
engines: [RFD4, LocalCDR, BindCraft2, PPIFlow]
tags: [target, tfr1, dimer, oom, vhh]
status: verified
horon_refs: [guard_tfr1_oom_offload, sensor_tfr1_offload_confirmed]
---

# TFR1 靶点科研档案（Homodimer · VHH）

## 构象与显存约束

- TFR1 官方评测构型为全长 **1467 aa 同源二聚体**（严禁截断或删减链以规避显存不足）。
- 官方 `ESMFold2 (fp32 + full_msa)` 实测峰值显存约 `20.0 GB`；必须开启 `esmc_offload + triangle_early_release + lm_pair_offload`，且任务显存申请 `>= 21.5 GB`。
- 对应 Horon 硬守卫：`guard_tfr1_oom_offload`（由 `sensor_tfr1_offload_confirmed` 放行）。

## 探索与精修策略

- 参见 [[04_models_and_recipes/RFD4_Partial_Diffusion]] 与 [[04_models_and_recipes/Multi_Engine_Selection]]。
- 遇到连续 `NO_CONTACT` 或 `INTERFACE_SLIP` 时参见 [[03_experiments/Failure_Signatures_Playbook]] 切换表位热点，避免在错误对接位点上空耗序列微调。

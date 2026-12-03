---
id: exp-noise-band
type: experiment
tags: [evaluation, referee, noise-band, 5-seed, ipsae]
status: verified
horon_refs: [principle_noise_band_5seed, guard_eval_protocol_immutable]
---

# 官方评测协议与 0.008 噪声带基线

## 不可篡改裁判口径

- 锁定评测：`ESMFold2 (fp32 folding + bf16 ESMC) + full_msa + Type==asym ipSAE_min`。
- 每条结算结果执行 **零 GPU 独立复算**（误差必须 `< 1e-5`）以及 `G0–G3` 确定性硬门禁。

## 噪声带与多随机种子晋级

- 跨节点、跨目录复现噪声带基线为 **`0.008 ipSAE_min`**。
- 任何精修停臂阈值与 RSI 帕累托 A/B 判据均不得低于 `0.008`；内部冠军晋级必须通过 `5-seed (42..46)` 核验，确保 `worst` 与 `mean` 同步不退步。
- 参见 [[04_models_and_recipes/Multi_Engine_Selection]] 与 [[03_experiments/Failure_Signatures_Playbook]]。

# 锁定评测协议与确定性门禁（不可篡改裁判）

## 1. 官方锁定评测口径

- **折叠引擎**：`Biohub/ESMFold2` 完整版 + `ESMC-6B`，folding `float32` + ESMC `bfloat16`，靶点采用完整官方构建体与真实多聚体计量比（`TFR1` 同源二聚体、`TL1A`/`TNFA` 同源三聚体）及 `full_msa`，binder `msa="empty"`、无模板。
- **大体系显存卸载**：对 `TFR1`（1467 aa）等大体系自动启用 `esmc_offload + triangle_early_release + caller_release + lm_pair_offload`，严禁截断靶点或删减链来掩盖 OOM。
- **主评价指标**：`Type == asym` 双向分别计算 `ipSAE`（`PAE cutoff = 10.0 Å`），取 `ipSAE_min = min(T→B, B→T)`；跨赛道统一对照天然配体基线 `ctrl_ratio = floor / ctrl_ipsae_min`。
- **零 GPU 独立复算**：每条入库预测都由 `src/science/scoring/diagnostics.py` 独立复算，要求 `|recomputed - reported| < 1e-5`。
- **复现噪声带与双口径**：跨卡复现噪声带基线为 **`0.008`**；内部冠军换代与收敛判定统一看 **5-seed (`42..46`) `worst` 与 `mean` 同步不退步**，防止单种子尖峰（`SEED_SPIKE`）。

## 2. Fail-Closed 门禁（G0–G3）

| 门禁 | 检验项 | 处置 |
| :--- | :--- | :--- |
| **G0** | 20 种标准氨基酸、赛道长度（`VHH: 100–150`，`minibinder: 40–100`）、VHH FR1/FR4/`Cys>=2`、已知黑名单原创性 | 格式违规硬拒；`NGLYC_MOTIF` 等可开发性风险做软标注保留 |
| **G1** | 单体自洽折叠 `plddt_binder` | `< 72` 记 `UNFOLDED_DOMAIN`，批次前 4 条全未折叠自动早停止损 |
| **G2** | 官方 `ipSAE_min` 与零 GPU 独立复算校验 | 复算差值 `> 1e-5` 记 `RECOMPUTE_MISMATCH` |
| **G3** | 完整装配体与声明糖链重原子碰撞检查 | `< 1.5 Å` 硬拒；`1.5–2.0 Å` 细审；未覆盖糖链显式保持 `NOT_EVALUATED` |

## 3. 裁判不可篡改红线

`src/science/scoring/esmfold2_runner.py`、`src/science/scoring/metrics.py`、`src/science/gate/submit_gate.py` 构成锁死裁判，同时受 Horon `guard_eval_protocol_immutable` 守卫与 L3b 沙盒白名单双重保护，严禁任何自主 RSI 修改。

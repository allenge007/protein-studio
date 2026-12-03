# Horon 可执行记忆、SAG2(JEV) 召回与多维 RSI 闭环

## 1. 为什么放弃 Auto-Dream 与重型轨迹追踪

固定协议科研刷分拥有完全客观、可自动验证的反馈信号（`ipSAE_min`、`gpu_useful_ratio`、`tokens_per_eval`、`wall_sec`）。相比 Langfuse 级全轨迹追踪或周期性全量重写摘要（容易发生 Context Collapse 且被动不查），本系统采用**双轨记忆 + 双层 RSI**：

- **数值账本（`flywheel.sqlite`）**：维护 MAP-Elites 质量-多样性精英库、预测缓存、GPU 遥测与 L3a 参数演进；
- **认知电路（`memory.sqlite`）**：借鉴 [Horon](https://github.com/Dataojitori/horon) 架构，把可证伪的科学规律和工程教训存成短节点与可执行守卫（Guard），结合 **SAG2（默认 JEV Decisions API）** 两跳召回与 ACE 增量实证计数。

## 2. Horon 认知电路（`src/memory/`）

每个概念节点具备明确角色（`role`）：
- `plain`：静态科学规律、验证通过的配方（`recipe`）、失败归因（`failure_sig`）与靶点卡，携带一句话 `when_to_read` 触发书腰与 `evidence_json`。
- `sensor`：传入感知器，挂在 `sensor_hooks` 上（监听 `tool_call` / `tool_result` / `eval_settled` / `user_message`），先正则匹配、可选调用 JEV 是非题判定点火，按 `lifespan`（`turn`/`session`/`permanent`）管理电位。
- `logic` / `guard`：组合逻辑与工具拦截门阀，通过 `compose_members`（`AND`/`OR`/`CHAIN`）和 `inhibitions`（一票否决抑制边）计算通断；当 Pi 触发 `tool_call` 时在 `< 20 ms` 内完成门控校验，违规直接 `block` 并返回对应记忆卡。

## 3. SAG2 两跳检索（默认 JEV + 离线无缝降级）

1. **Hop 0（FTS5 BM25 + CJK Bi-gram）**：活跃节点 `<= 60` 时全量入池，否则按 BM25 粗筛 Top-40。
2. **Hop 1（JEV Decisions API，默认）**：通过 `src/memory/jev.py` 向 `/decisions` 发送各节点的 `when_to_read` 书腰打分；配置通过统一的 `configs/local/settings.yaml`（`memory_jev` 段，兼容旧 `memory_jev.yaml`）或环境变量 `DECISIONS_*` / `INFRA_DECISIONS_ENV` 注入，断网或关闭时自动降级本地 BM25 词法分。
3. **Hop 2（共读转移图 + 关键词扩展）**：对 Hop 1 高分种子沿 `concept_transitions`（Horon 共读边）与领域实体词展开 1 跳并重排，附带 `[YOU MAY ALSO NEED]` 联想推荐。

## 4. 两层多维 RSI 闭环（`src/rsi/`）

| 层级 | 触发频率 | 优化目标 | 验证门禁 |
| :--- | :--- | :--- | :--- |
| **L3a（0-Token 在线）** | 每 N 个 Worker 周期 | 实测 VRAM 自校准、MAP-Elites UCB1 算力分配、2 轮 `<=0.008` 收敛停臂、ACE 记忆增益更新与零效配方自动 `retired` | 确定性统计阈值与噪声带保护 |
| **L3b（隔离沙盒）** | 持续瓶颈越界或手动 `rsi_sandbox_eval`（24h 冷却） | 生成/精修超参、调度策略或代码优化 | 不可篡改裁判检查 → Gate A (`pytest`) → Gate B 多维帕累托小批 A/B（`ipsae_min` / `gpu_useful_ratio` / `tokens_per_eval` / `wall_sec` 至少一项严格改善且零回归） |

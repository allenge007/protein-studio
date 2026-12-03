# Horon 可执行神经记忆、Obsidian SAG2-Wiki 与 E0–E3 自进化（RSI）闭环

## 1. 为什么放弃 Langfuse 重型轨迹追踪与向量库

固定协议蛋白质设计具备天然客观、可自动验证的物理/结构反馈信号（`ipSAE_min`、`pLDDT`、`gpu_useful_ratio`、`tokens_per_eval`、`wall_sec`）。相比重型全轨迹 Trace 或周期性全量重写摘要（容易发生 Context Collapse）以及难以解释的向量检索，本系统构建了**三层正交记忆 + E0–E3 神经符号自进化**：

1. **数值账本（`flywheel.sqlite`）**：维护 MAP-Elites 质量-多样性精英库、多随机种子预测缓存、6 引擎实证效率画像（`EngineRegistry`）、动态 `strategy_policy`、GPU 遥测与 DGM 风格演进档案库（`evolution_archive`）。
2. **Horon 可执行短记忆与神经反射回路（`memory.sqlite`）**：借鉴 [Horon](https://github.com/Dataojitori/horon) 架构，把高频工程红线与科研条件反射编译成 `Sensor → Logic → Guard / Trigger` 可执行回路，搭配 **分级人类审阅提交（Review Commit & Rollback）**，并只通过 `kb_path` 指向长知识文档。
3. **Obsidian 科研知识库与无 Embedding SAG2-Wiki（`src/wiki/`）**：以 100% 兼容 Obsidian 的 Markdown + YAML Frontmatter + `[[wikilinks]]` 沉淀靶点档案、文献调研、失败模式复盘、多模型指南与 RSI 进化提案（默认初始化于 Git 忽略的 `runs/vault/`，可在 `configs/local/settings.yaml` 的 `wiki_vault_dir` 自定义）；完全**零向量库**，采用 **SQLite FTS5 BM25 隐式超图 + `[[wikilinks]]`/Backlinks 显式图 + JEV Decisions API 多跳检索**（断网无缝回退 BM25）。

## 2. Horon 神经符号回路与分级 Review Commit（`src/memory/`）

每个概念节点具备明确角色（`role`）：
- `plain`：验证通过的精修配方（`recipe`）、失败签名归因（`failure_sig`）、科研原则与靶点卡，携带 `when_to_read` 触发书腰与可选 `kb_path` 知识库指针。
- `sensor`：传入感知器，挂在 `sensor_hooks` 上（监听 `tool_call` / `tool_result` / `eval_settled` / `user_message` / `rsi_tick` / `failure_burst` / `arm_stagnant`），正则预筛后可选调用 JEV 是非题点火，按 `lifespan`（`turn`/`session`/`permanent`）管理电位。
- `logic` / `guard`：组合逻辑与前置工具拦截门阀（`< 20 ms`），通过 `compose_members`（`AND`/`OR`/`CHAIN`）和 `inhibitions`（一票否决抑制边）计算通断；例如拦截 `TFR1` 二聚体显存不足提交、锁定裁判源码不可篡改。
- `trigger`：RSI 策略反射效应器（`policy_triggers` 表），当上游生理/科研传感器点亮且未被抑制边否决时，在冷却窗口外自动执行有界策略微调（如动态调整 `gen:eval` 算力配比）或向 `research_agendas` 队列派发定向调研 / 切模型议程。

### 分级 Review Commit 与一键 Rollback（`review_snapshots`）
为防止自进化漂移且不拖慢日常实验，所有演进变更按风险分级治理：
- **低风险有界变更（`post_commit`）**：`plain` 概念增改、有界在线 `gen:eval` 步长微调（`Δ ≤ 0.15`）、Obsidian 笔记写入 —— 立即生效并自动保留变更前基线快照（`before_json`），可在 Studio `待审与提交` 面板、CLI `review rollback` 或 `/research review` 一键回滚。
- **高杠杆结构性变更（`pre_approval`）**：新增/修改 `guard` / `trigger` 神经元、重大策略/引擎权重切换（`Δ > 0.15` 或启停引擎）、`L3b` 隔离沙盒代码/Skill 补丁合入 —— 仅暂存为 `pending` 状态（`pending_approval=1`，不会激活），必须经人工审阅 Before/After Diff 后点击 **批准提交（Approve & Commit）** 才正式生效。

## 3. 无 Embedding SAG2-Wiki 多跳检索（`src/wiki/`）

1. **增量索引（`runs/_flywheel/wiki_index.sqlite`）**：按文件 `mtime + sha256` 增量解析 YAML Frontmatter、标题段落（`wiki_passages` + `FTS5` 索引，支持 CJK Bi-gram）与 `[[wikilinks]]` 双向链接（自动忽略代码块内的示例写法）。
2. **Hop 0 → Hop 1**：BM25 粗筛 Top-K 段落后，由 JEV Decisions API（默认 `typesafe/jev-preview`）结合查询上下文判别打分（自动排除 `_templates/` 与 `log.md` 噪点；离线自动回退 BM25）。
3. **Hop 2..3 双通道多跳展开**：对高分种子同时沿 **Obsidian `[[wikilinks]]` + Backlinks 显式图** 与 **SAG2 隐式 BM25 高显著度领域术语激活** 展开关联段落，再由 JEV 在累积证据链条件下二次重排。

## 4. 前沿 E0–E3 多层次自进化（RSI）闭环（`src/rsi/` & `src/worker/`）

| 层级 | 触发机制 | 演进对象 | 治理与安全门禁 |
| :--- | :--- | :--- | :--- |
| **E0（执行基座）** | 持续运行（0-LLM） | 6 引擎统一注册表（`BREADTH_DE_NOVO` / `PARTIAL_DIFFUSION` / `LOCAL_CDR_EVOLVE` / `BINDCRAFT2_DESIGN` / `PPIFLOW_GEN` / `POINT_POLISH`）+ 工作守恒双阶段 `gen:eval` 槽位调度 | 不可篡改 `ESMFold2` 裁判 + G0–G3 确定性代码门禁 |
| **E1（L3a 在线 0-Token + Horon 反射）** | 每个 Worker RSI 周期 | 实测 VRAM 自校准、引擎加权 MAP-Elites UCB1、`≤ 0.008` 噪声带停臂、Horon 生理信号触发 `gen:eval` 配比自动平衡 | 有界参数钳位（`clamp_policy`）+ `post_commit` 可回滚快照 |
| **E2（议程驱动科研与多模型试验）** | Horon `trigger` 产出 `research_agendas`（停滞撞天花板 / 表位失联暴发） | 原生 Pi 检索 SAG2-Wiki、按需开展文献/模型调研、开启 `BindCraft2` / `PPIFlow` 替代引擎对照臂，结论写入 Vault 并更新 Horon 神经节点 | 重大策略/引擎权重切换走 `pre_approval` Review Commit |
| **E3（L3b DGM 隔离沙盒演进）** | 指标结构性越界或手动 `rsi_sandbox_eval` | 在隔离 `git worktree` 中验证策略/Skill/代码补丁，记入 `evolution_archive` 与 `05_rsi_proposals/<id>.md` | 不可篡改裁判检查 → Gate A（`pytest`）→ Gate B 多维帕累托实跑 → 人工 `Approve & Commit` |

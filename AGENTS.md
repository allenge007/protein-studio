# AGENTS.md — 跨 Agent 协作准则与不可妥协工程红线

本仓库是一个 **Pi-Native 全自动蛋白质干实验科研 Agent 系统**：原生 `pi` 为唯一 Agent 主脑，通过顶层 `skills/`、标准 MCP Server（`src/mcp_server/`）与超薄扩展（`pi/extension.ts`）驱动纯确定性 Python 科学底座、Horon+SAG2(JEV) 记忆引擎与多维数值 RSI 闭环。

## 一、 目录分区与权责边界

| 目录 | 性质与职责 | 协作规则 |
| :--- | :--- | :--- |
| **`docs/`** | 系统唯一权威设计文档 | 只描述当前架构、锁定评测协议、记忆/RSI 机制与数据 Schema；不存放学习笔记或历史草稿 |
| **`skills/`** | 科研方法论与操作协议（一等公民） | 5 个高内聚 Skill；`.agents/skills` 与 `.pi/skills` 均软链至此，严禁复制多份 |
| **`pi/` & `.pi/`** | Pi 原生接入层 | 超薄 `pi/extension.ts`（Horon Hook 护栏、状态条、`/research`、`/dashboard`）与 `.pi/mcp.json` |
| **`src/`** | 正交核心实现 | `core/`（存储·GC·本机配置）、`science/`（靶点·生成·评分·门禁）、`compute/`、`memory/`（Horon+SAG2-JEV）、`rsi/`、`worker/`（0-LLM 后台保活）、`mcp_server/`、`dashboard/` |
| **`configs/`** | 共享科学协议、模板与种子库 | 个人凭据、SSH/compute-hub、JEV 配置与本机环境一律写入 Git 忽略的 `configs/local/` |
| **`runs/`** | 唯一运行时产物区（Git 忽略） | 所有实验数据只写入 `runs/_shared_targets/` 与 `runs/_flywheel/`，严禁散落项目根或 `src/` |

## 二、 五条不可妥协工程铁律

1. **客观裁判不可篡改（Hermetic Referee）**：锁定评测口径为官方 `ESMFold2 (fp32 folding + bf16 ESMC) + full_msa + Type==asym ipSAE_min`；任何自主 RSI 修改严禁擅动 `src/science/scoring/esmfold2_runner.py`、`metrics.py` 或 `src/science/gate/submit_gate.py`。
2. **全量谱系审计，零静默丢弃**：每条生成序列在 `flywheel.sqlite` 保留永久唯一 `candidate_id`、父本谱系、`rejection_reasons` 与 `diagnostic_sig`；四级 GC 仅释放未晋级 L0 的大体积结构/压缩包，绝不删除审计行。
3. **Fail-Closed 确定性代码门禁**：所有 `G0`（赛道/长度/原创性）、`G1`（单体自洽）、`G2`（零 GPU `ipSAE_min` 独立复算 `< 1e-5`）、`G3`（多聚体与糖链无碰撞）核验必须由确定性 Python 代码执行，不以自然语言推断代替。
4. **数值账本与认知记忆分离**：分数、VRAM、吞吐、Token 比等数值由 `flywheel.sqlite` 与 MAP-Elites/UCB1 管理；`memory.sqlite`（Horon+SAG2-JEV）只记录高密度可证伪经验、共读联想边与可执行 `tool_guard` 护栏，禁止全量重写式摘要。
5. **Layer 1 离线活性与个人配置隔离**：`src/worker/` 必须在所有 LLM 离线、断网或网关限流时持续派卡、回收、GC 与跑 L3a 0-Token RSI；共享代码严禁写死个人路径、网关地址、模型 ID 或凭据。

# 总体架构与模块边界（Pi-Native vNext）

## 1. 设计理念：反转控制面

本系统以 **原生 `pi` 为唯一 Agent 主脑与交互内核**，所有领域能力通过标准插件机制接入：

1. **顶层 `skills/`**：5 个高内聚科研与 RSI 协议（`research-director`、`target-prep`、`design-engines`、`verify-and-gate`、`rsi-evolution`），由根 `package.json` 及 `.pi/skills` / `.agents/skills` 符号链接统一暴露。
2. **标准 MCP Server（`src/mcp_server/`）**：纯 Python stdlib JSON-RPC 2.0 stdio 服务，通过 `.pi/mcp.json` 自动接入 Pi（并天然兼容 Antigravity / Claude Code / Codex），暴露 **13 个高内聚工具**（覆盖状态/精英、多引擎开臂与提交、确定性核验、Horon 记忆召回与写入、Obsidian SAG2-Wiki 检索与沉淀、L3a/L3b RSI 与 Review Commit 治理）。
3. **超薄 Pi Extension（`pi/extension.ts`）**：通过 `before_agent_start` 注入实时 7 靶点精简简报与待审/议程计数，通过 `tool_call` / `tool_result` 接入 Horon 可执行记忆守卫，并提供 `/research`（含 `review` / `agendas` / `engines` / `wiki` 子命令）与 `/dashboard` 命令。
4. **永不阻塞的 0-LLM 后台 Worker（`src/worker/`）**：纯 Python 连续推进远端 GPU 工作守恒 `gen:eval` 槽位派发、产物回收、零 GPU 独立复算、四级存储 GC 与 L3a 0-Token RSI（含 Horon 生理反射电路），保证在所有 LLM 离线或网关限流时集群算力持续满转。

## 2. 模块职责矩阵（9 个正交包）

| 模块 | 职责边界 | 严禁越界 |
| :--- | :--- | :--- |
| `src/core/` | SQLite WAL 账本（`flywheel.sqlite`）、MAP-Elites 查询、四级 GC、种子导入、统一本机配置（`configs/local/settings.yaml`）与通用工具 | 不导入科学模型权重或 LLM 逻辑；主脑模型与网关限流统一交由外部 LLM 网关 + 原生 `pi` 管理 |
| `src/science/` | 纯确定性科学引擎：`target/`、`generators/`（RFD4 De Novo & Partial / MPNN / Local CDR / BindCraft2 / PPIFlow / PointPolish）、`scoring/`（ESMFold2 / ipSAE / 诊断）、`gate/`（G0–G3） | 不持有控制面状态或调度逻辑 |
| `src/compute/` | 算力路由抽象：`compute-hub` REST 客户端、SSH 集群监测与回退 | 不耦合业务打分规则 |
| `src/memory/` | Horon SQLite 认知电路（`memory.sqlite`：`Sensor → Logic → Guard / Trigger`）、SAG2(JEV 默认 / BM25 回退) 两跳召回、`review_snapshots` 分级审阅回滚、`research_agendas` 议程队列 | 不替代数值账本记录原始实验指标；不存储长篇研究报告全文 |
| `src/wiki/` | Obsidian 兼容 Markdown 科研知识库（`configs/vault_template/` → `runs/vault/`）、SQLite FTS5 增量段落/双链索引、零向量库 SAG2-Wiki 多跳检索（`[[wikilinks]]` + 隐式术语激活 + JEV 重排） | 严禁引入重型向量库或 Embedding 依赖 |
| `src/rsi/` | E1–E3 多层自进化：`policy.py`（动态 `gen:eval` 与引擎权重策略）、`online.py`（L3a 0-Token 校准与 Horon 反射）、`archive.py`（DGM 演进档案库）、`offline.py`（L3b `git worktree` 帕累托沙盒） | 严禁修改锁定评测裁判文件 |
| `src/worker/` | 纯确定性后台 GPU 作业调度、6 引擎统一注册表（`engine_registry.py`）与工作守恒 `gen:eval` 双阶段派发 | 零 LLM 调用 |
| `src/mcp_server/` | 13 个标准化 MCP 工具（stdio JSON-RPC 2.0） | 不直接做长耗时阻塞推理 |
| `src/dashboard/` | HTTP REST API（`/api/flywheel/*`、`/api/memory/*`、`/api/evolution/*`、`/api/wiki/*`）与 Protein Studio 静态托管（3D Mol*、Horon 图谱与 Review Commit、Obsidian SAG2-Wiki 阅读检索、RSI 策略与 6 引擎画像） | 不绕过确定性门禁与 Review Commit 边界 |

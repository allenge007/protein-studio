# 总体架构与模块边界（Pi-Native vNext）

## 1. 设计理念：反转控制面

本系统以 **原生 `pi` 为唯一 Agent 主脑与交互内核**，所有领域能力通过标准插件机制接入：

1. **顶层 `skills/`**：5 个高内聚科研与 RSI 协议（`research-director`、`target-prep`、`design-engines`、`verify-and-gate`、`rsi-evolution`），由根 `package.json` 及 `.pi/skills` / `.agents/skills` 符号链接统一暴露。
2. **标准 MCP Server（`src/mcp_server/`）**：纯 Python stdlib JSON-RPC 2.0 stdio 服务，通过 `.pi/mcp.json` 自动接入 Pi（并天然兼容 Antigravity / Claude Code / Codex），暴露 10 个高内聚工具。
3. **超薄 Pi Extension（`pi/extension.ts`）**：通过 `before_agent_start` 注入实时 7 靶点精简简报，通过 `tool_call` / `tool_result` 接入 Horon 可执行记忆守卫，并提供 `/research` 与 `/dashboard` 命令。
4. **永不阻塞的 0-LLM 后台 Worker（`src/worker/`）**：纯 Python 连续推进远端 GPU 派发、产物回收、零 GPU 独立复算、四级存储 GC 与 L3a 0-Token RSI，保证在所有 LLM 离线或网关限流时集群算力持续满转。

## 2. 模块职责矩阵（8 个正交包）

| 模块 | 职责边界 | 严禁越界 |
| :--- | :--- | :--- |
| `src/core/` | SQLite WAL 账本（`flywheel.sqlite`）、MAP-Elites 查询、四级 GC、种子导入、统一本机配置（`configs/local/settings.yaml`）与通用工具 | 不导入科学模型权重或 LLM 逻辑；主脑模型与网关限流统一交由外部 LLM 网关 + 原生 `pi` 管理 |
| `src/science/` | 纯确定性科学引擎：`target/`、`generators/`（RFD4 Partial / MPNN / Local CDR）、`scoring/`（ESMFold2 / ipSAE / 诊断）、`gate/`（G0–G3） | 不持有控制面状态或调度逻辑 |
| `src/compute/` | 算力路由抽象：`compute-hub` REST 客户端、SSH 集群监测与回退 | 不耦合业务打分规则 |
| `src/memory/` | Horon SQLite 认知电路（`memory.sqlite`）、SAG2(JEV 默认 / BM25 回退) 两跳召回、`tool_guard` 实时拦截 | 不替代数值账本记录原始实验指标 |
| `src/rsi/` | L3a 在线 0-Token 自校准/UCB/收敛/记忆反馈 + L3b 隔离 `git worktree` 帕累托 A/B 门禁 | 严禁修改锁定评测裁判文件 |
| `src/worker/` | 纯确定性后台 GPU 作业调度与双引擎批次生成 | 零 LLM 调用 |
| `src/mcp_server/` | 10 个标准化 MCP 工具（stdio JSON-RPC 2.0） | 不直接做长耗时阻塞推理 |
| `src/dashboard/` | 轻量只读 HTTP API（`/api/flywheel/*`、`/api/memory/*`）与 Studio 3D 静态托管 | 零控制面侵入 |

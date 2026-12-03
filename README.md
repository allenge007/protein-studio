<div align="center">

<img src="docs/assets/logo.svg" alt="Protein Studio Logo" width="96" height="96" />

# Protein Studio

**Pi-Native 全自动蛋白质干实验设计与自进化（RSI）科研系统**

*Autonomous Protein Binder Design · Hermetic ESMFold2 Referee · Horon Executable Memory · Multi-Metric RSI*

<p>
  <img src="https://img.shields.io/badge/Architecture-Pi--Native%20MCP-3b82f6?style=flat-square" alt="Pi-Native MCP" />
  <img src="https://img.shields.io/badge/Referee-ESMFold2%20fp32%20%2B%20ipSAE__min-10b981?style=flat-square" alt="ESMFold2 Hermetic Referee" />
  <img src="https://img.shields.io/badge/Memory-Horon%20%2B%20SAG2--JEV-f59e0b?style=flat-square" alt="Horon + SAG2-JEV" />
  <img src="https://img.shields.io/badge/Evolution-L3a%20%2F%20L3b%20RSI-6366f1?style=flat-square" alt="L3a/L3b RSI" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Studio-React%20%2B%20Mol*-0ea5e9?style=flat-square&logo=react&logoColor=white" alt="React + Mol*" />
</p>

<p>
  <a href="#为什么是-protein-studio">产品亮点</a> •
  <a href="#工作台实景展示">工作台实景</a> •
  <a href="#系统架构与科学闭环">系统架构</a> •
  <a href="#快速上手">快速上手</a> •
  <a href="#目录结构与文档导航">文档导航</a>
</p>

</div>

---

<div align="center">
  <img src="docs/assets/studio-overview.png" alt="Protein Studio — 系统实时协作拓扑与七赛道工作台" width="100%" />
  <br />
  <sub><strong>Protein Studio 工作台</strong>：从 Pi 主脑与 Horon 红石守卫，经七赛道双引擎工作流，实时分流至 Compute-Hub GPU（生成优化 / 官方裁判）并沉淀至 G0–G3 确定性门禁与 L0 存储。</sub>
</div>

---

## 为什么是 Protein Studio？

传统的 AI-for-Science 自动化脚本往往把 LLM、算力调度、记忆摘要和结构评测揉成脆弱的巨型胶水代码：模型一断线就全盘停摆，Agent 容易“自我放水”篡改评价口径，历史教训也只会沉睡在冗长的 Markdown 日志里。

**Protein Studio** 采用 **Pi-Native 反转控制面** 架构——把认知决策、可执行护栏、科学计算与确定性裁判彻底正交解耦：

| 核心维度 | 设计理念与关键能力 |
| :--- | :--- |
| **Pi-Native 反转控制面** | 原生 `pi` 作为唯一 Agent 主脑，通过 **10 个高内聚 MCP 工具**、**5 套科学方法论 Skill** 与超薄扩展（`pi/extension.ts`）直接驱动确定性 Python 科学底座；模型路由与限流交由外部 LLM 网关 + 原生 `pi`（`/model`），零厂商绑定。 |
| **不可篡改客观裁判** | 锁定官方 `ESMFold2 (fp32 folding + bf16 ESMC) + full_msa + Type==asym ipSAE_min`；每条结果均执行 **零 GPU 独立复算**（误差 `< 1e-5`）与 **G0–G3 确定性代码门禁**，拒绝自然语言“口头核验”。 |
| **双引擎科学优化** | **广筛探索**（新骨架 × 6–9 ProteinMPNN）+ **双轨精修**（主轨 `RFD4 Partial Diffusion t=0.03/0.05`，辅轨 `PAE 引导 6-位点 CDR 局部进化`）+ 多随机种子 **5-Seed Worst Floor** 晋级机制，配合 MAP-Elites 保持 Top-20 骨架多样性。 |
| **Horon + SAG2(JEV) 记忆** | 借鉴 [Horon](https://github.com/Dataojitori/horon) 红石逻辑电路，将历史避坑编译为挂在 Pi `tool_call` Hook 上的可执行守卫（如拦截 `TFR1` 同源二聚体 OOM、锁定裁判源码）；支持 **SAG2-JEV** 语义两跳召回与共读联想，断网自动无缝降级至本地零延迟 **FTS5 BM25**。 |
| **多维数值 RSI 自进化** | **L3a（0-Token 在线）**：实测 VRAM 自校准、MAP-Elites + UCB1 算力分配、噪声带（`≤ 0.008`）收敛停臂、记忆实证增益计数与自动淘汰；**L3b（隔离沙盒 A/B）**：仅在指标结构性越界时于隔离 `git worktree` 中进化代码/配方，过 Gate A 单测 + Gate B 帕累托实跑才合入。 |
| **0-LLM 永不阻塞飞轮** | 后台 Worker（`src/worker/`）与主脑完全解耦：即使所有 LLM 离线或限流，依旧基于单文件 SQLite WAL 持续派卡、断点续传（PID + 产物数对账）、四级磁盘 GC（10 GB 软回收 / 20 GB 硬熔断）并维持 L3a 在线自校准。 |

---

## 工作台实景展示

### 1. 3D 复合物结构与多核验分析工作台

内置 **Mol\* WebGL** 交互式 3D 结构视窗，实时呈现靶点-结合蛋白复合物（表面与折叠 / 链着色 / pLDDT 着色）、双轨精修臂遥测（`PARTIAL_DIFFUSION` & `LOCAL_CDR_EVOLVE`）、官方多随机种子 `ipSAE_min` Worst Floor、`0-GPU` 独立复算偏差（`|Δ| 0e+0`）以及完整的门禁与谱系留痕。

<div align="center">
  <img src="docs/assets/studio-target-3d.png" alt="Protein Studio — 3D 复合物结构与官方多核验工作台" width="100%" />
</div>

### 2. Horon + SAG2(JEV) 可执行知识图谱与红石守卫

在统一暗色观星台界面下可视化全部概念节点、**传感器→守卫抑制回路**（Sensor / Guard）与共读联想边；支持百级节点 4 层可扩展渲染（3 级语义 LOD、四叉树零重叠碰撞、主题自动簇聚合、1-Click 仅看召回子图），并可直接在网页发起实时 `SAG2-JEV` / `BM25` 情境召回与护栏规则审查。

<div align="center">
  <img src="docs/assets/studio-horon-memory.png" alt="Protein Studio — Horon + SAG2-JEV 可执行知识图谱" width="100%" />
</div>

> **个人配置与共享代码完全隔离**：看板右上角内置无密钥 **⚙️ 运行参数设置** 弹窗，可随时调整 Compute-Hub 地址、Worker 最大并发数、巡检间隔与 JEV 记忆开关，自动写入 Git 忽略的 `configs/local/settings.yaml` 并原样保留本机密钥引用。

---

## 系统架构与科学闭环

```mermaid
flowchart LR
  subgraph CP["控制面与认知核心 (Control Plane)"]
    PI["Pi 原生主脑<br/>外部网关 + /model"]
    SK["5 套科研 Skills<br/>10 个高内聚 MCP 工具"]
    HR["Horon + SAG2-JEV<br/>tool_call 红石守卫 & 联想记忆"]
    PI <--> SK
    PI <--> HR
  end

  subgraph FW["Layer 1: 0-LLM 永不阻塞飞轮 (SQLite WAL)"]
    WK["Flywheel Worker<br/>UCB1 调度 · 断点续传"]
    L3A["L3a 0-Token RSI<br/>VRAM 校准 · MAP-Elites · 早停"]
    L3B["L3b 沙盒 A/B 进化<br/>git worktree + 帕累托门禁"]
    WK <--> L3A
    L3A -.->|结构性越界触发| L3B
  end

  subgraph GPU["Compute-Hub GPU 算力池"]
    GEN["生成与优化<br/>RFD4 微扰 · ProteinMPNN · CDR"]
    REF["ESMFold2 官方裁判 (锁定)<br/>fp32 + full_msa + asym ipSAE_min"]
  end

  subgraph SINK["确定性门禁与资产沉淀"]
    GATE["G0–G3 确定性代码门禁<br/>0-GPU ipSAE 复算 (< 1e-5)"]
    GC["四级存储与 GC<br/>L0 精简留存 · 10G/20G 熔断"]
    GATE --> GC
  end

  SK --> WK
  WK --> GEN
  GEN --> REF
  WK --> REF
  REF --> GATE
  GC --> L3A
  GATE -.->|失败诊断签名| HR
```

### 五条不可妥协的工程铁律

1. **客观裁判不可篡改（Hermetic Referee）**：任何自主 RSI 进化严禁触碰 `src/science/scoring/esmfold2_runner.py`、`metrics.py` 与 `src/science/gate/submit_gate.py`，并受 Horon `guard_eval_protocol_immutable` 硬守卫保护。
2. **全量谱系审计，零静默丢弃**：每条生成序列在 `flywheel.sqlite` 保留永久唯一 `candidate_id`、父本谱系、`rejection_reasons` 与 `diagnostic_sig`；四级 GC 仅释放未晋级 L0 的大体积中间产物，绝不删除审计行。
3. **Fail-Closed 确定性代码门禁**：`G0`（赛道/长度/原创性）、`G1`（单体自洽）、`G2`（零 GPU `ipSAE_min` 复算 `< 1e-5`）、`G3`（多聚体与糖链无碰撞）全部由确定性 Python 执行。
4. **数值账本与认知记忆分离**：分数、VRAM、吞吐与 UCB 优先级归 `flywheel.sqlite` 管理；`memory.sqlite` 只沉淀高密度可证伪经验、共读联想边与可执行 `tool_guard`。
5. **离线活性与个人配置隔离**：`src/worker/` 支持在 LLM 完全离线时独立保活；所有个人凭据、网关与本机环境严格隔离在 Git 忽略的 `configs/local/`。

---

## 快速上手

### 1. 环境准备

```bash
git clone https://github.com/allenge007/protein-studio.git
cd protein-studio

python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
```

> 如需二次开发 Protein Studio 前端看板，进入 `src/dashboard/studio` 运行 `npm install && npm run build`（仓库已内置预编译产物，开箱即用）。

### 2. 初始化本机运行配置（Git 忽略，零侵入）

```bash
cp configs/settings.example.yaml configs/local/settings.yaml
```

按需在 `configs/local/settings.yaml` 中填写你的 `compute_hub_url`、`worker.max_concurrent` 与可选的 `memory_jev` 语义召回网关（留空或关闭时自动回退本地零延迟 BM25）。

### 3. 初始化记忆与检查基线

```bash
# 初始化 Horon 红石守卫与初始科研记忆
.venv/bin/python -m src.cli memory bootstrap

# 查看七赛道基线、队列与 Horon 记忆概览
.venv/bin/python -m src.cli status

# 体验 SAG2-JEV 语义召回与离线 BM25 降级
.venv/bin/python -m src.cli memory recall "TFR1 二聚体跑 ESMFold2 爆显存怎么处理"
.venv/bin/python -m src.cli memory recall "TFR1 二聚体跑 ESMFold2 爆显存怎么处理" --offline
```

### 4. 三步启动完整科研闭环

```bash
# 终端 1：启动 Protein Studio 实时 3D 看板 (http://127.0.0.1:8765/)
.venv/bin/python -m src.cli dashboard --port 8765

# 终端 2：启动 0-LLM 后台 GPU 飞轮（可先用 --max-cycles 1 试跑一轮）
.venv/bin/python -m src.cli worker --daemon

# 终端 3：启动原生 Pi 科研主脑（进入后用 /model 选模型，/research status 查看态势）
pi
```

> **模型与网关说明**：主脑模型切换、多提供商聚合与限流直接由你外部的 LLM 网关和原生 `pi`（`~/.pi/agent/models.json`）统一管理，项目内部不再重复维护限流配置。

---

## 目录结构与文档导航

```text
protein_design/
├── skills/                 # 5 套高内聚科研方法论 Skill（.agents/skills & .pi/skills 软链至此）
├── pi/ & .pi/              # 超薄 Pi 原生扩展（Horon tool_call 护栏、状态条、/research、/dashboard）与 MCP 配置
├── src/
│   ├── core/               # SQLite WAL 账本、四级 GC、本机 settings.yaml 配置加载
│   ├── science/            # 靶点准备、双引擎生成器（RFD4/MPNN/CDR）、锁定 ESMFold2 裁判、G0–G3 门禁
│   ├── compute/            # Compute-Hub 与多节点 GPU 调度抽象层
│   ├── memory/             # Horon 红石逻辑电路记忆引擎 + SAG2(JEV / BM25) 两跳召回
│   ├── rsi/                # L3a 0-Token 在线校准 & L3b git-worktree 帕累托沙盒进化
│   ├── worker/             # 0-LLM 后台保活与断点续传调度器
│   ├── mcp_server/         # 零外部依赖 JSON-RPC 2.0 MCP Server
│   └── dashboard/          # Protein Studio（React + Mol* 3D + Horon 知识图谱 + ⚙️ 设置弹窗）
├── configs/                # 共享科学协议、模板与种子目录（个人配置隔离在 configs/local/）
├── docs/                   # 权威架构设计文档与视觉资产
└── tests/                  # 205+ Python 确定性单元测试 & Studio 前端测试
```

### 延伸阅读

- [总体架构与模块边界](docs/architecture.md) — Pi-Native 反转控制面、8 个正交模块与 MCP 工具清单
- [锁定评测协议与确定性门禁](docs/evaluation_protocol.md) — 官方 `ESMFold2` 口径、`ipSAE_min` 零 GPU 复算、噪声带与 G0–G3 门禁
- [Horon 可执行记忆与多维 RSI 闭环](docs/memory_and_rsi.md) — 红石逻辑守卫、SAG2 两跳召回与 L3a/L3b 自进化机制
- [数据契约与四级存储生命周期](docs/data_schema.md) — `flywheel.sqlite` / `memory.sqlite` Schema 与 L0–L3 存储 GC
- [跨 Agent 协作准则与工程红线](AGENTS.md) — 面向人类开发者与多 Agent 协作的不可妥协规则

---

<div align="center">
  <sub>Built with <strong>Pi</strong> · <strong>Horon</strong> · <strong>ESMFold2</strong> · <strong>RFD4</strong> · <strong>ProteinMPNN</strong> · <strong>Mol*</strong></sub>
</div>

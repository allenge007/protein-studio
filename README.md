<div align="center">

<img src="docs/assets/logo.svg" alt="Protein Studio Logo" width="96" height="96" />

# Protein Studio

**Pi-Native 全自动蛋白质干实验设计与自进化（RSI）科研系统**

*Autonomous Protein Binder Design · Hermetic ESMFold2 Referee · Horon Neuro-Symbolic RSI · Obsidian SAG2-Wiki*

<p>
  <img src="https://img.shields.io/badge/Architecture-Pi--Native%2013%20MCP-3b82f6?style=flat-square" alt="Pi-Native MCP" />
  <img src="https://img.shields.io/badge/Referee-ESMFold2%20fp32%20%2B%20ipSAE__min-10b981?style=flat-square" alt="ESMFold2 Hermetic Referee" />
  <img src="https://img.shields.io/badge/Memory-Horon%20Circuits%20%2B%20Review%20Commit-f59e0b?style=flat-square" alt="Horon Circuits" />
  <img src="https://img.shields.io/badge/Knowledge-Obsidian%20SAG2--Wiki%20(0--Embed)-0ea5e9?style=flat-square" alt="Obsidian SAG2-Wiki" />
  <img src="https://img.shields.io/badge/Evolution-E0--E3%20RSI%20%2B%206%20Engines-6366f1?style=flat-square" alt="E0-E3 RSI" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" />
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
  <img src="docs/assets/studio-overview.png" alt="Protein Studio — 七赛道进展条与自主蛋白质设计工作台" width="100%" />
  <br />
  <sub><strong>Protein Studio 工作台</strong>：支持全局 <code>6h / 24h / 72h / 全部</code> URL Hash 时间窗，首屏以<strong>七赛道 5-seed Floor 进展条</strong>与去重核心遥测总览近期增益、评价增量与四级存储水位。</sub>
</div>

<br />

<div align="center">
  <img src="docs/assets/studio-topology.png" alt="Protein Studio — 三列等高对齐系统实时协作拓扑与变化时间线" width="100%" />
  <br />
  <sub><strong>系统实时协作拓扑</strong>：控制面（Pi / Horon / 0-LLM Worker / 6 引擎 RSI）→ 七赛道表格对齐工作流 → Compute-Hub GPU（动态 <code>gen:eval</code> / 锁定官方裁判）与 G0–G3 门禁 / L0 存储，下方汇聚近期 5-seed Floor 刷新、RSI 自适应与 Director 巡检时间线。</sub>
</div>

---

## 为什么是 Protein Studio？

传统的 AI-for-Science 自动化脚本往往把 LLM、算力调度、记忆摘要和结构评测揉成脆弱的巨型胶水代码：模型一断线就全盘停摆，Agent 容易“自我放水”篡改评价口径，历史教训也只会沉睡在冗长的 Markdown 日志里。

**Protein Studio** 采用 **Pi-Native 反转控制面** 架构——把认知决策、可执行护栏、科学计算与确定性裁判彻底正交解耦：

| 核心维度 | 设计理念与关键能力 |
| :--- | :--- |
| **Pi-Native 主脑与 RSI 自省唤醒** | 原生 `pi` 作为唯一 Agent 主脑，通过 **13 个高内聚 MCP 工具**（含实时集群/READY 环境摘要）、**5 套科学方法论 Skill** 与超薄扩展（`pi/extension.ts`）驱动底座；配套 **RSI 自省驱动 Director Autopilot**——以**世界状态新颖性门控**（默认 `0m` 无强制冷却、仅故障/空转退避）+ **预聚合七靶点精英简报** + **RSI 效率与防冗余反馈**替代僵化限流，在真实科学增量时立刻高效决策。 |
| **不可篡改客观裁判** | 锁定官方 `ESMFold2 (fp32 folding + bf16 ESMC) + full_msa + Type==asym ipSAE_min`；每条结果均执行 **零 GPU 独立复算**（误差 `< 1e-5`）与 **G0–G3 确定性代码门禁**，拒绝自然语言“口头核验”。 |
| **六引擎、多卡分片与 100% 家族聚类** | `EngineRegistry` 统一纳管 **6 种设计模式**（按唯一序列 `(engine_mode, target_id, seq_sha256)` 去重计算真实强命中率与效率），内置 **运行时自适应多卡评测分片（Eval Sharding）**、分片终态汇合屏障、空轮次自动闭合收敛与 `--drain` 安全排空止血；新增确定性骨架/CDR 聚类器（`src/core/clustering.py`），在线生成即分配 `cluster_id` 并支持全量历史回填，彻底消除单种子冒充 5-seed Floor 与同序列重复计数。 |
| **Horon 神经反射与 Post-Commit** | 借鉴 [Horon](https://github.com/Dataojitori/horon) 红石逻辑电路，构建 `Sensor → Logic → Guard / Trigger` 可执行回路（含探索冗余与单轮 Token 过胖自省传感器）；遵循原生 **乐观先行（Post-Commit + 1-Click Rollback）**——记忆节点、Wiki 与策略改动不阻塞、直接生效并留存基线快照，配套 GitHub 风格红绿行级 Diff 随时 Commit 或一键回滚（仅裁判红线与 L3b 源码合入保留预审）。 |
| **Obsidian 无向量 SAG2-Wiki** | 100% 兼容 **Obsidian** 的 Markdown + `[[wikilinks]]` 科研知识库，沉淀靶点档案、文献综述、模型画像与 RSI 提案；零 Embedding / 零向量库，基于 **SQLite FTS5 BM25 隐式超图 + 双链反向链接 + JEV 多跳判别**，断网无缝回退 BM25。 |
| **E0–E3 多层可验证 RSI** | **E1（L3a 0-Token + Horon 反射）**：实测 VRAM 自校准（含 24 GB 卡实证封顶防锁死）、运行时分片时长校准、引擎加权 UCB1、`≤ 0.008` 噪声带停臂、探索冗余/短命臂诊断与 `gen:eval` 动态平衡；**E2（Director RSI 自省试验）**：世界状态新颖性即时唤醒 `pi` 结合边际 ROI 写复盘并开持久臂；**E3（L3b DGM 沙盒档案）**：隔离 `git worktree` 过 Gate A + Gate B 帕累托实跑后进入人类 Pre-Merge 审阅。 |
| **0-LLM 永不阻塞飞轮与只读安全看板** | 后台 Worker（`src/worker/`）与主脑完全解耦：即使所有 LLM 离线或限流，依旧基于单文件 SQLite WAL 持续派卡、断点续传（PID + 产物数对账）、在途任务保护型四级磁盘 GC（10 GB 软回收 / 20 GB 硬熔断）并维持 E1 在线自校准；Dashboard 读模型全量使用 SQLite `mode=ro` 隔离读写，写接口强制 `Host/Origin/X-Studio-Token` CSRF 校验，资产下载严格白名单隔离 `.sqlite`。 |

---

## 工作台实景展示

### 1. 唯一序列去重 3D 工作台、家族折叠与 5-Seed 演进曲线

顶部展示七靶点近期窗口 Δ 与 **5-Seed Floor 演进曲线与评测分布图**（历史收敛臂自动收拢至可折叠效率排行表，告别几十条历史臂刷屏）；下方工作台**按唯一序列聚合跨别名官方多种子复评**，拆分为 **已验证 Floor (5-seed) / 初筛补评 / 未评测 / 拦截审计** 四档并支持可自由展开/收起的骨架家族分组；右侧内置 **Mol\* WebGL** 交互式 3D 复合物视窗、可点击父本谱系、`S42–S46` 多种子与 G3 碰撞/糖链核验明细、`0-GPU` 独立复算偏差（`Δ0e+0`）及相对父本突变位点高亮。

<div align="center">
  <img src="docs/assets/studio-target-3d.png" alt="Protein Studio — 3D 复合物结构与官方多核验工作台" width="100%" />
</div>

### 2. Horon 流体记忆星图、原位聚焦轨道与分级 Review Commit

采用高分 HTML5 Canvas **流体星座（Living Constellation）**呈现全部 Horon 概念与神经回路：缩略星图直接呈现人类可读的中文标题与摘要，以紧凑几何星点区分角色（`●` 锚点/配方、`○` Sensor 传感器、`■` Guard 守卫、`◆` Trigger 策略触发器），辅以柔和呼吸光晕、带流光粒子的二次贝塞尔共读边、`→` 策略触发边与 `—|` 抑制断路端帽。点击任意星点即在**原位平滑展开焦点轨道**（左侧上游/抑制传感器、右侧下游节点与 Obsidian `kb` 卫星），并配套带 **GitHub 风格红绿行级 LCS Unified Diff** 的 **待审与提交（Review Commit & 1-Click Rollback）** 人工把关队列。

<div align="center">
  <img src="docs/assets/studio-horon-memory.png" alt="Protein Studio — Horon 流体记忆星图与神经反射回路" width="100%" />
  <br />
  <sub><strong>Horon 记忆星图总览</strong>：20 个可执行神经概念（含探索冗余与单轮 Token 自省传感器）以中文标题与触发摘要自然聚簇为星座，支持自由拖拽、滚轮缩放、角色筛选与实时 SAG2-JEV 情境召回点亮。</sub>
</div>

<br />

<div align="center">
  <img src="docs/assets/studio-horon-orbit.png" alt="Protein Studio — Horon 原位聚焦轨道与概念详情抽屉" width="100%" />
  <br />
  <sub><strong>原位焦点轨道（Focal Orbit）</strong>：聚焦 <code>#4 TFR1 防爆显存守卫</code>，左弧展示放行传感器 <code>#3 TFR1 卸载参数已确认</code> 与抑制边（<code>—|</code>），右弧连接下游诊断节点，右侧同步展开工具守卫与经验正文抽屉。</sub>
</div>

<br />

<div align="center">
  <img src="docs/assets/studio-horon-review.png" alt="Protein Studio — Horon Post-Commit 红绿行级 LCS Unified Diff 审阅队列" width="100%" />
  <br />
  <sub><strong>待审与提交（Horon Post-Commit + 1-Click Rollback）</strong>：Pi 自主沉淀的神经概念与策略变更直接生效并留存基线快照，以 GitHub 风格红绿行级 LCS Diff 呈现增量变化（支持 0-Diff 自动抵消、行内字符高亮、跳转星图与关联 Wiki 报告），随时 Commit 归档或一键回滚。</sub>
</div>

### 3. 零向量库 Obsidian 科研知识库（SAG2-Wiki 多跳检索）

内置 100% 兼容 **Obsidian** 的三栏科研知识库工作台（默认位于 Git 忽略的 `runs/vault/`，可在右上角设置绑定任意本地 Vault）：左侧为**递归可折叠文件树**（支持目录/标签即时筛选与模板折叠），中间内嵌 **`react-markdown` + `remark-gfm`** 渲染引擎（完整支持 GFM 表格、代码块与表内 `[[wikilinks]]` 跳转），右侧常驻**文档大纲（TOC）、反向链接与出链图谱**；全程**零 Embedding / 零向量库**，由 SQLite FTS5 BM25 隐式超图 + JEV Decisions API 驱动 1–3 跳证据链检索。

<div align="center">
  <img src="docs/assets/studio-wiki.png" alt="Protein Studio — 零向量库 Obsidian SAG2-Wiki 三栏知识库工作台" width="100%" />
  <br />
  <sub><strong>Obsidian SAG2-Wiki 三栏科研知识库</strong>：递归可折叠文件树 + 内嵌 GFM Markdown 表格与表内双链渲染 + 右侧文档大纲 / 反向链接 / 出链图谱，配合上方 1–3 跳无向量检索栏。</sub>
</div>

### 4. E1–E3 自进化、时间窗遥测与去重 `EngineRegistry`

支持全局 `6h / 24h / 72h / 全部` 时间窗交互式零抖动 Sparkline（基于滚动窗口末次观测采样，恒定零值信号自动折叠为状态徽章）、**自主科研主脑（Director Autopilot）RSI 事件驱动与透明审计台**（世界状态新颖性闸门、语义化 **RSI 探索效率与防冗余自省卡片**、全透明回合审计与一键手动唤醒）、带二次确认弹窗的动态 `gen:eval` 槽位配比、**按唯一序列去重的 6 大引擎实证画像表**、实时集群 GPU 矩阵及 DGM 沙盒演进档案库；全站提供 Light 与 4 级层次 Dark 主题无缝切换。

<div align="center">
  <img src="docs/assets/studio-rsi-engines.png" alt="Protein Studio — 72h 时间窗交互遥测、Director RSI 自省审计与动态 Gen:Eval 策略台" width="100%" />
</div>

> **个人配置与共享代码完全隔离**：看板右上角内置无密钥 **⚙️ 运行参数设置** 弹窗，可随时热更新 Compute-Hub 地址、Worker 并发数、Obsidian `wiki_vault_dir`、JEV 召回以及 **Director Autopilot 开关、冷却分钟数（默认 `0` = 纯 RSI 无强制冷却）、24h 防失控保险丝（默认 `48`，`0` = 无上限）与新评价阈值**，自动写入 Git 忽略的 `configs/local/settings.yaml` 并原样保留本机密钥引用。

---

## 系统架构与科学闭环

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Figure 1 — Protein Studio Pi-Native Autonomous Protein Design, Horon Neuro-Symbolic RSI & SAG2-Wiki Architecture" width="100%" />
  <br />
  <sub><strong>Figure 1 · 系统总体架构</strong>：<strong>(a)</strong> RSI 自省驱动 Pi 科研主脑（5 Skills · 13 MCP · 世界状态新颖性门控与预聚合简报）、Horon 神经符号回路（<code>Sensor → Guard / Trigger</code> + 原生 Post-Commit / L3b Pre-Merge）与零向量库 Obsidian SAG2-Wiki；<strong>(b)</strong> 0-LLM 飞轮按动态 <code>gen:eval</code> 配比与<strong>运行时自适应多卡评测分片</strong>驱动 Compute-Hub 统一 GPU 池（6 引擎 <code>EngineRegistry</code> → 锁定 ESMFold2 官方裁判）并经 G0–G3 门禁沉淀至 L0；<strong>(c)</strong> E1 在线生理反射（24 GB 显存封顶 / 分片与冗余诊断）、E2 RSI 自省 Director 复盘与多模型试验、E3 DGM 隔离沙盒（<code>Gate A + Gate B</code> 帕累托 → 人工 Pre-Merge）自进化闭环。</sub>
</div>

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
# 初始化 Horon 红石守卫/策略触发器与 Obsidian 科研知识库
.venv/bin/python -m src.cli memory bootstrap
.venv/bin/python -m src.cli wiki init

# 查看七赛道基线、6 引擎画像、动态策略与 Horon 记忆概览
.venv/bin/python -m src.cli status
.venv/bin/python -m src.cli review engines

# 常用运维工具：历史聚类回填 & 按需安全排空/止停单臂
.venv/bin/python -m src.cli backfill-clusters --dry-run
.venv/bin/python -m src.cli halt-arm <ARM_ID> --drain --reason "manual stop"

# 体验无 Embedding 的 SAG2-Wiki 多跳知识检索与 Horon Review Commit 队列
.venv/bin/python -m src.cli wiki search "TFR1 二聚体 NO_CONTACT 怎么切换模型"
.venv/bin/python -m src.cli review list
```

### 4. 启动完整自主科研闭环

```bash
# 终端 1：启动 Protein Studio 实时 3D 看板 (http://127.0.0.1:8765/)
.venv/bin/python -m src.cli dashboard --port 8765

# 终端 2：启动 0-LLM 后台 GPU 飞轮（可先用 --max-cycles 1 试跑一轮）
.venv/bin/python -m src.cli worker --daemon

# 终端 3（可选自动巡检）：启动事件驱动 Pi Director 守护进程（0-Token 水位监听，无科学增量不唤醒）
.venv/bin/python -m src.cli director --daemon --interval-sec 120
# 或查看闸门水位 / 手动跑单轮复盘：
# .venv/bin/python -m src.cli director --status
# .venv/bin/python -m src.cli director --once --force

# 随时交互接管：直接启动原生 Pi 科研主脑（进入后用 /model 选模型，/research status 查看态势）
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
│   ├── core/               # SQLite WAL 账本（含 mode=ro 与高频覆盖索引）、确定性聚类器、四级 GC、本机 settings.yaml 加载
│   ├── science/            # 靶点准备、多引擎生成器（RFD4/MPNN/CDR/BindCraft2/PPIFlow/PointPolish）、锁定 ESMFold2 裁判、G0–G3 门禁
│   ├── compute/            # Compute-Hub 与多节点 GPU 调度抽象层
│   ├── memory/             # Horon 红石逻辑电路（Sensor/Guard/Trigger）、Review Commit 与 SAG2(JEV/BM25) 两跳召回
│   ├── wiki/               # Obsidian Markdown 科研知识库、FTS5 双链索引与无 Embedding SAG2-Wiki 多跳引擎
│   ├── rsi/                # E1–E3 多层自进化（动态策略、Horon 生理反射、DGM 档案库与 git-worktree 帕累托沙盒）
│   ├── director/           # RSI 自省驱动 Pi 科研主脑唤醒器（世界状态新颖性门控、预聚合简报、效率防冗余诊断与全量审计）
│   ├── worker/             # 0-LLM 后台保活、EngineRegistry 去重画像、自适应多卡评测分片、空轮闭合与工作守恒 gen:eval 调度器
│   ├── mcp_server/         # 零外部依赖 JSON-RPC 2.0 MCP Server（13 工具）
│   └── dashboard/          # Protein Studio（只读聚合 read_models、CSRF 护栏、React + Mol* 3D + Horon 星图/Diff + SAG2-Wiki + 遥测）
├── configs/                # 共享科学协议、Obsidian 初始模板（vault_template/）与种子目录（个人配置隔离在 configs/local/）
├── docs/                   # 权威架构设计文档与视觉资产
└── tests/                  # 256+ Python 确定性单元测试 & 11 项 Studio 前端集成测试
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

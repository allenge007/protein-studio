---
id: vault-index
type: index
tags: [index, map, protein-studio]
status: verified
---

# Protein Studio 科研知识库地图（Obsidian Vault）

本目录是 100% 兼容 **Obsidian** 的无 Embedding 科研知识库，与 **Horon 可执行神经记忆**（`memory.sqlite`）协同工作：
- **Horon 短记忆**：记录高频条件反射、`Sensor → Logic → Guard / Trigger` 可执行回路与共读边，并用 `kb:` 指向这里的长文档；
- **Obsidian Vault**：沉淀完整靶点档案、文献调研、模型画像、实验对比分析与 RSI 进化提案，由 **SAG2-Wiki**（BM25 隐式超图 + `[[wikilinks]]` + JEV 多跳判别）检索。

## 核心导航

- [[log|科研演进编年史 (Log)]]
- **靶点档案** (`01_targets/`)：[[01_targets/TFR1|TFR1 同源二聚体档案]]
- **文献调研** (`02_literature/`)：存放前沿蛋白设计方法、表位生物学与新模型对比调研
- **实验复盘** (`03_experiments/`)：[[03_experiments/Evaluation_and_Noise_Band|官方评测与噪声带基线]] · [[03_experiments/Failure_Signatures_Playbook|五类失败诊断手册]]
- **模型与配方** (`04_models_and_recipes/`)：[[04_models_and_recipes/Multi_Engine_Selection|多模型选择与动态配比指南]] · [[04_models_and_recipes/RFD4_Partial_Diffusion|RFD4 Partial Diffusion]] · [[04_models_and_recipes/Local_CDR_Evolve|PAE-Guided Local CDR]]
- **RSI 进化提案** (`05_rsi_proposals/`)：存放 L3b 沙盒提案、Review Commit 记录与帕累托复盘

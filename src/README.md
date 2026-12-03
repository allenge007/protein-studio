# 生产实现目录

实现状态以 [完整计划](../docs/02_system_design/implementation_master_plan.md) 和真实运行证据为准。

- `agent_runtime/`：用户现有 Pi 的 RPC、原生项目扩展、独立阶段会话和主脑目标解析。
- `orchestration/`：单写者账本、可读运行编号、阶段批次、限流/公平调度、控制 API 与 CLI；远端作业恢复与完整科学推进正在接入。
- `environment/`：隔离环境、Linux 离线包与固定科学权重准备；安装与 GPU/模型验证分别记录。
- `common/`：通用集群 skill 的薄引用；监控、派发、身份核对、日志回收和归属明确的作业取消不依赖本项目科学逻辑。
- `target/`：`dossier.py` 保存真实 UniProt、PDB、SIFTS 和文献来源；Pi 阶段会话据此形成卷宗与策略。S1 负责实际映射、双视图、表位和 MSA。
- `generators/`：S2–S3 核心适配器职责为 RFantibody、RFdiffusion 和 ProteinMPNN；未实测的能力不得标为完成。
- `scoring/`：S4–S6 便宜过滤、快筛、赛事对齐复核和有限交叉精评。现有 `ensemble_ranker.py` 保留为历史内部策略，不等同于已完成的赛事工作流。
- `gate/`：S7 科学核验、全量审计、多样性选择及如实导出。
- `ui/`：沿用原型的三页实际数据看板、产物读取、实际 Cα/糖链与 PAE 预览；缺失数据明确留空。

运行产物只进入 `runs/`。科学来源和候选谱系持续保留；固定三模型五种子不是默认协议，未标定的软阈值不作通用淘汰线。

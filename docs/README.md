# 系统设计文档（vNext）

本目录仅保留描述当前系统的 **4 份权威设计文档**（历史学习资料与旧竞赛复盘已外迁归档）：

- [总体架构与模块边界](architecture.md)：Pi-Native 反转控制面、8 个正交 Python 模块、MCP 工具面、超薄 Pi 扩展与 0-LLM 后台保活 Worker。
- [锁定评测协议与确定性门禁](evaluation_protocol.md)：官方 `ESMFold2 (fp32 + full_msa)`、`ipSAE_min` 零 GPU 独立复算、双口径噪声带（`0.008`）与 G0–G3 硬门禁。
- [Horon 可执行记忆与多维 RSI 闭环](memory_and_rsi.md)：Horon 红石逻辑电路（`plain/sensor/logic/guard`）、SAG2（JEV 默认 + BM25 离线降级）两跳召回、ACE 实证计数淘汰与 L3a/L3b 自进化。
- [数据契约与四级存储生命周期](data_schema.md)：`flywheel.sqlite`、`memory.sqlite`、标准化种子清单（[rsi_baseline_seeds.csv](../configs/seeds/rsi_baseline_seeds.csv)）与 L0–L3 存储 GC。

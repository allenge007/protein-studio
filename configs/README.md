# 配置归属（Pi-Native Flywheel）

| 内容 | 保存位置 | Git |
|---|---|---|
| 锁定科学协议、引擎目录、生成默认参数、评分漏斗与模板 | `configs/protocol.yaml`、`engines.yaml`、`generators.yaml`、`scoring_funnel.yaml`、`frameworks/vhh/`、`vault_template/` | 提交 |
| 本机统一运行参数模板（compute-hub URL、Worker 并发、Director 门控、JEV 开关） | `configs/settings.example.yaml` | 提交 |
| 本机运行参数与个人凭据引用（SSH/Token 路径、JEV env_file 等） | `configs/local/settings.yaml` | 忽略 |
| 活跃科学模型（ESMFold2 / RFD4 / ProteinMPNN / BindCraft2 / PPIFlow）环境清单 | `configs/environments/` | 提交 |

## 使用约定

1. 本机运行参数统一由 `configs/local/settings.yaml` 管理（可从 `configs/settings.example.yaml` 复制，或在 Protein Studio 右上角设置弹窗直接编辑；`worker --daemon` 与 `director --daemon` 均支持热重载）。
2. GPU 集群节点、VRAM 租约与远端环境注册统一由本机 `compute-hub` 服务托管，不在共享配置中硬编码个人路径、Token 或 SSH 主机。
3. 严禁修改锁定评测协议 [protocol.yaml](protocol.yaml) 及裁判实现（`esmfold2_runner.py`、`metrics.py`、`submit_gate.py`）。

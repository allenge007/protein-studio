# 配置归属

| 内容 | 保存位置 | Git |
|---|---|---|
| 科学模型、输入协议、依赖版本、批量和评分策略 | 共享 YAML、环境锁文件、campaign 配置 | 提交 |
| SSH aliases、密码文件引用、远端根目录、解释器/权重路径、端口覆盖 | `configs/local/` | 忽略 |
| 项目 Pi 模型、网关、凭据引用与项目 MCP | `configs/local/pi-agent/`（`pi_profile: project`） | 忽略 |
| 用户 Pi 默认模型、provider、个人扩展与 MCP | 用户自己的 Pi 配置（旧部署默认） | 不复制进仓库 |
| 项目扩展代码与 skills | `.pi/extensions/`、`src/agent_runtime/`、`.agents/skills/` | 提交 |
| 私有项目级 Pi 设置或 MCP 配置 | `.pi/settings.json`、`.pi/mcp.json` | 忽略 |
| 实际版本、模型选择与配置摘要 | 对应 run 的 manifest / 任务记录 | 运行产物，不提交 |

Pi 语言模型和用于蛋白质生成/评分的科学模型是两类配置：前者由用户会话决定；后者决定实验方法，随 campaign 共享和版本管理。

如需后台优先使用个人指定模型，在忽略的`configs/local/runtime.yaml`设置`model_preferences`和`model_fallbacks`；先在优先池内切换，再用临时备用模型，默认15分钟后于下一模型轮次回到优先池。空优先池保留Pi默认选择，交互会话显式切换仍有效。通用模板不包含实际provider或模型ID。

独立模式的单模型只需原生 JSON [网关示例](pi.models.example.json) 与 `pi_profile: project`。后台服务需能解析 Pi 的凭据引用；当前 shell 的临时变量未必传给 launchd。多网关按真实上游额度使用 [运行配置模板](runtime.local.example.yaml) 的精确 `models` 条目；旧的 `providers` 分组仍可用。启用档位后，同档满载或故障不借用其他档位。

## 当前可用：集群工具

从 [通用集群模板](../.agents/skills/cluster-gpu-manager/assets/cluster.example.yaml) 创建自己的 `configs/local/cluster.yaml`，填入已有 SSH aliases。密钥或 ssh-agent 足够时无需密码配置；密码文件模式使用随 skill 提供的原生 askpass，不要求安装 sshpass。

```bash
python3 .agents/skills/cluster-gpu-manager/scripts/cluster_ctl.py discover
python3 .agents/skills/cluster-gpu-manager/scripts/cluster_ctl.py serve --config configs/local/cluster.yaml
```

`discover` 只列举具体 alias；实时操作必须明确指定配置。`dashboard.output_dir` 相对配置文件所在目录解析，例如本地配置内可用 `../../runs/infrastructure/<site_id>/current`。`~/.ssh/config` 与 loopback `8765` 是可覆盖的通用默认。

## 执行环境映射

共享 `executors.yaml` 只声明适配器和设备需求；从 `executors.local.example.yaml` 创建本地部署映射。尚未验证的环境不写成已就绪，不以 `latest` 镜像、假主机或未标定的显存数字代替验证。

共享执行器声明描述模型职责，本地映射提供实际部署路径；实验参数由“共享策略 → campaign → 本次任务显式参数”确定。不把 Pi/provider 设置并入这个覆盖层。当前控制器使用 `configs/local/executors.yaml`，其中 cluster_config 相对该文件解析；远端解释器、source 和 weights 使用绝对路径。

每个 GPU 环境的 `validated_nodes` 是新作业的节点资格名单（节点名或 SSH alias）；完成共享目录核验和该模型真实小样例后再加入，并保留 `validation_evidence` / `reuse_validation_evidence`。未填写名单的环境等待准备，不对全体节点隐式放行。T1/T2 消费池分别按各自的模型资格和实际资源计算容量，再按各池高低水位限制生产。删除资格不会取消已派发作业，控制器仍核对原身份并回收结果。

本地环境可声明`qualification`，供主脑自动扩展节点：`kind`为prediction/backbone/sequence，`validation`引用成功的参考验证，`runner`和`spec`是远端相对文件名，`files`将远端相对文件名映射到本机样例路径，另记`min_vram_gb`、`expected_seconds`和`scope`。样例必须包含真实模型输入；预测spec中的runner摘要须一致。控制器复用现有解释器、源码和权重，不安装环境；产物通过后仅更新本地validated_nodes及逐节点证据。路径与SSH alias不进入共享配置，Pi模型配置仍由用户管理。环境或样例改变会产生不同资格身份，已有作业仍按原身份回收。

S6 CPU 指标依赖可用 `uv pip install --python .venv/bin/python '.[metrics]'` 安装固定 DockQ 源码；科学 GPU 模型依赖仍在各自隔离环境。测量协议见 [科学指标](../docs/02_system_design/scientific_metrics.md)。

本轮已把原 `cluster_rtai.yaml` 迁入本地配置并修正相对输出目录；原个人 Python 路径和远端部署选择保存在本地 `executors.yaml`，没有复制密码或 Pi 凭据。

入口、模型切换、联网工具与多人协作细节见 [配置和入口设计](../docs/02_system_design/configuration_and_entrypoints.md)。

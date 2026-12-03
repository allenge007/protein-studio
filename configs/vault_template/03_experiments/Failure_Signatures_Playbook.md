---
id: exp-failure-playbook
type: experiment
tags: [diagnostics, failure-signatures, no-contact, clash, unfolded]
status: verified
horon_refs: [principle_failure_signatures, trigger_epitope_literature_survey]
---

# 五类失败诊断签名处置手册

| 失败签名 | 结构学含义 | 推荐研究转向 |
| :--- | :--- | :--- |
| `NO_CONTACT` | 结合蛋白未触达靶点表位 | 停止序列微调；查靶点结构文献并更换表位热点或改用 [[04_models_and_recipes/Multi_Engine_Selection\|BindCraft2 / PPIFlow]] 重新生成骨架 |
| `CLASH_LOW_CONF` | 严重空间碰撞且界面低置信度 | 立即淘汰该父本骨架，切回骨架探索 |
| `UNFOLDED_DOMAIN` | 单体 `pLDDT < 72` 未折叠 | 检查 VHH FR1–FR4 框架锁与二硫键，适当降低 MPNN 温度 |
| `INTERFACE_SLIP` | 界面漂移（接触重叠 `< 20%`） | 加强表位约束或切换 [[04_models_and_recipes/RFD4_Partial_Diffusion\|低步长局部微扰]] |
| `SEED_SPIKE` | 5-Seed 极差 `> 0.15` 或 `worst < 0.25` | 移出精修父本池，防单种子过拟合；参见 [[03_experiments/Evaluation_and_Noise_Band]] |

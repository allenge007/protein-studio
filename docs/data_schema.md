# 数据契约与四级存储生命周期

所有运行时数据严格收口于 `runs/`（Git 忽略）：
- `runs/_shared_targets/<TARGET>/`：7 靶点唯一共享只读目录（`target_input.json` + `target_cached.a3m`，合计 ~14 MB）。
- `runs/_flywheel/flywheel.sqlite`：SQLite WAL 数值与谱系主库（目标 `< 100 MB`）。
- `runs/_flywheel/memory.sqlite`：Horon 可执行记忆与 SAG2 FTS5 索引库。
- `runs/_flywheel/assets/<TARGET>/<candidate_id>/`：仅保留晋级 L0 资产的主结构 `.cif` 与 `0.25 Å` `uint8` 量化 `pae_u8.npz`。

## 1. 标准化种子命名契约

种子清单位于 [`configs/seeds/rsi_baseline_seeds.csv`](../configs/seeds/rsi_baseline_seeds.csv)，遵循统一命名 **`{TARGET}-seed-{NN}`**（如 `EGFR-seed-01`），按 `(target_id, sequence)` 严格去重，原始杂乱命名与重复别名保存在 `legacy_name` / `legacy_aliases` 列，聚类编号统一为 `{TARGET}-C{NN}`。

重置导入命令：
```bash
.venv/bin/python -m src.cli import-seeds --csv configs/seeds/rsi_baseline_seeds.csv --reset
```

## 2. `flywheel.sqlite` 核心表

- `targets`：7 赛道规则、`shared_dir`、天然对照 `ctrl_ipsae_min`、L3a 动态 `calibrated_vram_gb`。
- `arms`：研究臂（`PARTIAL_DIFFUSION` / `LOCAL_CDR_EVOLVE` / `BREADTH_DE_NOVO`）、`recipe_json`、`best_floor_score`、`stagnant_rounds`、`gpu_hours_spent`、`priority_ucb`。
- `candidates`：全量不可删除审计表（`candidate_id`、`parent_cid`、`cluster_id`、`seq_sha256`、`t0_pass`、`rejection_reasons`、`diagnostic_sig`、`retention_tier`、`cif_relpath`、`pae_u8_relpath`）。
- `predictions`：按 `(candidate_id, protocol_digest, seed)` 唯一缓存；同官方协议自动 0-GPU 命中复用。
- `gpu_jobs` / `telemetry_snapshots` / `rsi_events` / `system_flags`。

## 3. 四级存储 GC（硬锁 `< 10–20 GB`）

- **L0 永久资产**：`ipsae_min >= 0.45` 或靶点 Top-50 或聚类代表保留主 `.cif` + 量化 `pae_u8.npz`；全量淘汰行仅留 ~300 B 数据库审计记录。
- **L1 热临时态**：`outputs.tar.gz`、远端 scratch、未晋级 `.cif` 与原始 `float32 confidence.npz` 在入库瞬间同步销毁。
- **L2 环形日志**：正常完成不写长日志；故障日志单文件 `<= 8 MB`、最多 5 份、48h 自动回收。
- **L3 双水位熔断**：超过 `10 GB` 触发同步 GC；GC 后仍 `>= 20 GB` 置 `disk_hold=true` 熔断新生产。

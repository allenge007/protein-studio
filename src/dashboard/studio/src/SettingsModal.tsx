import { useEffect, useState } from "react";
import { Bot, BrainCircuit, Cpu, RotateCcw, Save } from "lucide-react";
import { Button, Empty, Modal, Tag } from "./ui";
import { fetchJson, postJson, type LocalSettingsPayload } from "./api";

const DEFAULTS = {
  compute_hub_url: "http://127.0.0.1:8771",
  worker_max_concurrent: 4,
  worker_interval_sec: 15,
  jev_enabled: true,
  jev_base_url: "",
  jev_model: "",
  wiki_vault_dir: "",
  director_enabled: false,
  director_cooldown_minutes: 0,
  director_max_runs_per_day: 48,
  director_min_new_evals: 16,
  director_turn_timeout_sec: 480,
};

function parseBoundedInt(raw: string, min: number, max: number, label: string): number {
  const trimmed = raw.trim();
  if (!trimmed) throw new Error(`${label} 不能为空`);
  const n = Number(trimmed);
  if (!Number.isFinite(n) || !Number.isInteger(n) || n < min || n > max) {
    throw new Error(`${label} 必须为 ${min}–${max} 之间的整数`);
  }
  return n;
}

export function SettingsModal({
  open,
  onClose,
  onSaved,
}: {
  open: boolean;
  onClose: () => void;
  onSaved: (saved: LocalSettingsPayload) => void;
}) {
  const [loading, setLoading] = useState(false);
  const [loadFailed, setLoadFailed] = useState(false);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [error, setError] = useState("");
  const [hasEnvFile, setHasEnvFile] = useState(false);
  const [loadedDefaults, setLoadedDefaults] = useState<typeof DEFAULTS>(DEFAULTS);

  const [hubUrl, setHubUrl] = useState(DEFAULTS.compute_hub_url);
  const [maxConcurrent, setMaxConcurrent] = useState(String(DEFAULTS.worker_max_concurrent));
  const [intervalSec, setIntervalSec] = useState(String(DEFAULTS.worker_interval_sec));
  const [jevEnabled, setJevEnabled] = useState(DEFAULTS.jev_enabled);
  const [jevBaseUrl, setJevBaseUrl] = useState(DEFAULTS.jev_base_url);
  const [jevModel, setJevModel] = useState(DEFAULTS.jev_model);
  const [wikiVaultDir, setWikiVaultDir] = useState(DEFAULTS.wiki_vault_dir);
  const [directorEnabled, setDirectorEnabled] = useState(DEFAULTS.director_enabled);
  const [directorCooldown, setDirectorCooldown] = useState(String(DEFAULTS.director_cooldown_minutes));
  const [directorMaxRuns, setDirectorMaxRuns] = useState(String(DEFAULTS.director_max_runs_per_day));
  const [directorMinEvals, setDirectorMinEvals] = useState(String(DEFAULTS.director_min_new_evals));

  useEffect(() => {
    if (!open) return;
    let alive = true;
    setLoading(true);
    setLoadFailed(false);
    setDirty(false);
    setError("");
    fetchJson<LocalSettingsPayload>("/api/settings")
      .then((s) => {
        if (!alive) return;
        const resolved = {
          compute_hub_url: s.compute_hub_url || DEFAULTS.compute_hub_url,
          worker_max_concurrent: s.worker_max_concurrent ?? DEFAULTS.worker_max_concurrent,
          worker_interval_sec: s.worker_interval_sec ?? DEFAULTS.worker_interval_sec,
          jev_enabled: Boolean(s.jev_enabled),
          jev_base_url: s.jev_base_url || "",
          jev_model: s.jev_model || "",
          wiki_vault_dir: s.wiki_vault_dir || "",
          director_enabled: Boolean(s.director_enabled),
          director_cooldown_minutes: s.director_cooldown_minutes ?? DEFAULTS.director_cooldown_minutes,
          director_max_runs_per_day: s.director_max_runs_per_day ?? DEFAULTS.director_max_runs_per_day,
          director_min_new_evals: s.director_min_new_evals ?? DEFAULTS.director_min_new_evals,
          director_turn_timeout_sec: s.director_turn_timeout_sec ?? DEFAULTS.director_turn_timeout_sec,
        };
        setLoadedDefaults(resolved);
        setHubUrl(resolved.compute_hub_url);
        setMaxConcurrent(String(resolved.worker_max_concurrent));
        setIntervalSec(String(resolved.worker_interval_sec));
        setJevEnabled(resolved.jev_enabled);
        setJevBaseUrl(resolved.jev_base_url);
        setJevModel(resolved.jev_model);
        setWikiVaultDir(resolved.wiki_vault_dir);
        setDirectorEnabled(resolved.director_enabled);
        setDirectorCooldown(String(resolved.director_cooldown_minutes));
        setDirectorMaxRuns(String(resolved.director_max_runs_per_day));
        setDirectorMinEvals(String(resolved.director_min_new_evals));
        setHasEnvFile(Boolean(s.has_env_file));
      })
      .catch((e) => {
        if (alive) {
          setLoadFailed(true);
          setError(
            `${e instanceof Error ? e.message : "无法读取本地配置"}（已锁定保存，防止用默认值覆盖真实配置）`,
          );
        }
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [open]);

  const requestClose = () => {
    if (dirty && !saving && typeof window !== "undefined") {
      if (!window.confirm("有尚未保存的配置修改，确认放弃并关闭吗？")) return;
    }
    setDirty(false);
    onClose();
  };

  const handleResetDefaults = () => {
    setHubUrl(loadedDefaults.compute_hub_url);
    setMaxConcurrent(String(loadedDefaults.worker_max_concurrent));
    setIntervalSec(String(loadedDefaults.worker_interval_sec));
    setJevEnabled(loadedDefaults.jev_enabled);
    setJevBaseUrl(loadedDefaults.jev_base_url);
    setJevModel(loadedDefaults.jev_model);
    setWikiVaultDir(loadedDefaults.wiki_vault_dir);
    setDirectorEnabled(loadedDefaults.director_enabled);
    setDirectorCooldown(String(loadedDefaults.director_cooldown_minutes));
    setDirectorMaxRuns(String(loadedDefaults.director_max_runs_per_day));
    setDirectorMinEvals(String(loadedDefaults.director_min_new_evals));
    setDirty(false);
    setError("");
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (loadFailed) return;
    setSaving(true);
    setError("");
    try {
      const parsedMaxConc = parseBoundedInt(maxConcurrent, 1, 32, "最大并行 GPU 作业数");
      const parsedInterval = parseBoundedInt(intervalSec, 2, 300, "Worker 巡检间隔");
      const parsedCooldown = parseBoundedInt(directorCooldown, 0, 720, "Director 冷却分钟");
      const parsedMaxRuns = parseBoundedInt(directorMaxRuns, 0, 200, "24h 唤醒上限");
      const parsedMinEvals = parseBoundedInt(directorMinEvals, 1, 500, "新官方评价唤醒阈值");
      const saved = await postJson<LocalSettingsPayload>("/api/settings", {
        compute_hub_url: hubUrl.trim(),
        worker_max_concurrent: parsedMaxConc,
        worker_interval_sec: parsedInterval,
        jev_enabled: jevEnabled,
        jev_base_url: jevBaseUrl.trim(),
        jev_model: jevModel.trim(),
        wiki_vault_dir: wikiVaultDir.trim(),
        director_enabled: directorEnabled,
        director_cooldown_minutes: parsedCooldown,
        director_max_runs_per_day: parsedMaxRuns,
        director_min_new_evals: parsedMinEvals,
      });
      setDirty(false);
      onSaved(saved);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存配置失败");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal open={open} onClose={requestClose} title="运行参数设置">
      {loading ? (
        <Empty loading>正在读取 configs/local/settings.yaml…</Empty>
      ) : (
        <form
          className="studio-settings-form"
          onChange={() => setDirty(true)}
          onSubmit={(e) => void handleSubmit(e)}
        >
          {error && <div className="studio-settings-err">{error}</div>}

          <section className="studio-settings-sec">
            <div className="studio-settings-sec-head">
              <Cpu size={14} />
              <span>算力中心与 0-LLM Worker</span>
            </div>
            <label className="studio-settings-field">
              <span>Compute-Hub 地址</span>
              <input
                type="url"
                className="mono"
                value={hubUrl}
                onChange={(e) => setHubUrl(e.target.value)}
                placeholder="http://127.0.0.1:8771"
                required
              />
            </label>
            <div className="studio-settings-row2">
              <label className="studio-settings-field">
                <span>最大并行 GPU 作业数 (1–32)</span>
                <input
                  type="number"
                  min={1}
                  max={32}
                  step={1}
                  className="mono"
                  value={maxConcurrent}
                  onChange={(e) => setMaxConcurrent(e.target.value)}
                  required
                />
              </label>
              <label className="studio-settings-field">
                <span>Worker 巡检间隔（秒）</span>
                <input
                  type="number"
                  min={2}
                  max={300}
                  step={1}
                  className="mono"
                  value={intervalSec}
                  onChange={(e) => setIntervalSec(e.target.value)}
                  required
                />
              </label>
            </div>
          </section>

          <section className="studio-settings-sec">
            <div className="studio-settings-sec-head">
              <BrainCircuit size={14} />
              <span>Horon + SAG2-JEV 记忆召回（Decisions / 兼容网关）</span>
              {hasEnvFile && <Tag color="green">已关联本机密钥环境</Tag>}
            </div>

            <label className="studio-settings-switch">
              <div>
                <strong>启用 JEV 语义召回</strong>
                <small>关闭或留空地址时自动回退至本地零延迟 BM25 词法检索</small>
              </div>
              <input
                type="checkbox"
                checked={jevEnabled}
                onChange={(e) => setJevEnabled(e.target.checked)}
              />
            </label>

            <div className="studio-settings-row2">
              <label className="studio-settings-field">
                <span>Decisions API 网关地址（可选）</span>
                <input
                  type="url"
                  className="mono"
                  value={jevBaseUrl}
                  onChange={(e) => setJevBaseUrl(e.target.value)}
                  placeholder="https://api.example.com/v1"
                />
              </label>
              <label className="studio-settings-field">
                <span>JEV 判别模型名</span>
                <input
                  type="text"
                  className="mono"
                  value={jevModel}
                  onChange={(e) => setJevModel(e.target.value)}
                  placeholder="由本地配置提供"
                />
              </label>
            </div>

            <label className="studio-settings-field">
              <span>Obsidian 科研知识库目录（可选，留空默认 runs/vault）</span>
              <input
                type="text"
                className="mono"
                value={wikiVaultDir}
                onChange={(e) => setWikiVaultDir(e.target.value)}
                placeholder="runs/vault"
              />
            </label>
          </section>

          <section className="studio-settings-sec">
            <div className="studio-settings-sec-head">
              <Bot size={14} />
              <span>自主科研主脑（Director Autopilot 事件唤醒）</span>
              <Tag color={directorEnabled ? "green" : "neutral"}>
                {directorEnabled ? "已开启" : "已暂停"}
              </Tag>
            </div>

            <label className="studio-settings-switch">
              <div>
                <strong>启用 RSI 事件驱动自动唤醒（无强制冷却）</strong>
                <small>基于世界状态新颖性门控与 RSI 探索效率反馈自主推进；有新科学增量立即唤醒，世界无变化不空转</small>
              </div>
              <input
                type="checkbox"
                checked={directorEnabled}
                onChange={(e) => setDirectorEnabled(e.target.checked)}
              />
            </label>

            <div className="studio-settings-row2">
              <label className="studio-settings-field">
                <span>冷却间隔（分钟，0 = 纯 RSI 零强制冷却）</span>
                <input
                  type="number"
                  min={0}
                  max={720}
                  step={5}
                  className="mono"
                  value={directorCooldown}
                  onChange={(e) => setDirectorCooldown(e.target.value)}
                  required
                />
              </label>
              <label className="studio-settings-field">
                <span>24h 防失控保险丝（次，0 = 无硬上限）</span>
                <input
                  type="number"
                  min={0}
                  max={200}
                  step={1}
                  className="mono"
                  value={directorMaxRuns}
                  onChange={(e) => setDirectorMaxRuns(e.target.value)}
                  required
                />
              </label>
            </div>
            <label className="studio-settings-field">
              <span>新官方评价唤醒阈值（条）</span>
              <input
                type="number"
                min={1}
                max={500}
                step={1}
                className="mono"
                value={directorMinEvals}
                onChange={(e) => setDirectorMinEvals(e.target.value)}
                required
              />
            </label>
          </section>

          <p className="studio-settings-note">
            主脑模型切换、网关路由与限流统一交由 <strong>外部 LLM 网关 + 原生 pi（/model）</strong> 管理；此处仅保存无密钥运行参数至{" "}
            <code className="mono">configs/local/settings.yaml</code>，已有本机密钥引用会被原样保留。
          </p>

          <div className="studio-settings-actions">
            <Button type="button" variant="ghost" size="sm" onClick={handleResetDefaults} disabled={loadFailed}>
              <RotateCcw size={13} />
              <span>还原当前已保存值</span>
            </Button>
            <div className="studio-settings-actions-right">
              <Button type="button" variant="outline" size="sm" onClick={requestClose}>
                取消
              </Button>
              <Button type="submit" size="sm" disabled={saving || loadFailed}>
                <Save size={13} />
                <span>{saving ? "保存中…" : "保存配置"}</span>
              </Button>
            </div>
          </div>
        </form>
      )}
    </Modal>
  );
}

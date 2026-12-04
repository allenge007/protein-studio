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
  jev_model: "typesafe/jev-preview",
  wiki_vault_dir: "",
  director_enabled: false,
  director_cooldown_minutes: 0,
  director_max_runs_per_day: 48,
  director_min_new_evals: 16,
  director_turn_timeout_sec: 480,
};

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
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [hasEnvFile, setHasEnvFile] = useState(false);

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
    setError("");
    fetchJson<LocalSettingsPayload>("/api/settings")
      .then((s) => {
        if (!alive) return;
        setHubUrl(s.compute_hub_url || DEFAULTS.compute_hub_url);
        setMaxConcurrent(String(s.worker_max_concurrent ?? DEFAULTS.worker_max_concurrent));
        setIntervalSec(String(s.worker_interval_sec ?? DEFAULTS.worker_interval_sec));
        setJevEnabled(Boolean(s.jev_enabled));
        setJevBaseUrl(s.jev_base_url || DEFAULTS.jev_base_url);
        setJevModel(s.jev_model || DEFAULTS.jev_model);
        setWikiVaultDir(s.wiki_vault_dir || DEFAULTS.wiki_vault_dir);
        setDirectorEnabled(Boolean(s.director_enabled));
        setDirectorCooldown(String(s.director_cooldown_minutes ?? DEFAULTS.director_cooldown_minutes));
        setDirectorMaxRuns(String(s.director_max_runs_per_day ?? DEFAULTS.director_max_runs_per_day));
        setDirectorMinEvals(String(s.director_min_new_evals ?? DEFAULTS.director_min_new_evals));
        setHasEnvFile(Boolean(s.has_env_file));
      })
      .catch((e) => {
        if (alive) setError(e instanceof Error ? e.message : "无法读取本地配置");
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [open]);

  const handleResetDefaults = () => {
    setHubUrl(DEFAULTS.compute_hub_url);
    setMaxConcurrent(String(DEFAULTS.worker_max_concurrent));
    setIntervalSec(String(DEFAULTS.worker_interval_sec));
    setJevEnabled(DEFAULTS.jev_enabled);
    setJevBaseUrl(DEFAULTS.jev_base_url);
    setJevModel(DEFAULTS.jev_model);
    setWikiVaultDir(DEFAULTS.wiki_vault_dir);
    setDirectorEnabled(DEFAULTS.director_enabled);
    setDirectorCooldown(String(DEFAULTS.director_cooldown_minutes));
    setDirectorMaxRuns(String(DEFAULTS.director_max_runs_per_day));
    setDirectorMinEvals(String(DEFAULTS.director_min_new_evals));
    setError("");
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setError("");
    try {
      const saved = await postJson<LocalSettingsPayload>("/api/settings", {
        compute_hub_url: hubUrl.trim(),
        worker_max_concurrent: Number(maxConcurrent),
        worker_interval_sec: Number(intervalSec),
        jev_enabled: jevEnabled,
        jev_base_url: jevBaseUrl.trim(),
        jev_model: jevModel.trim(),
        wiki_vault_dir: wikiVaultDir.trim(),
        director_enabled: directorEnabled,
        director_cooldown_minutes: Number(directorCooldown),
        director_max_runs_per_day: Number(directorMaxRuns),
        director_min_new_evals: Number(directorMinEvals),
      });
      onSaved(saved);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "保存配置失败");
    } finally {
      setSaving(false);
    }
  };

  return (
    <Modal open={open} onClose={onClose} title="运行参数设置">
      {loading ? (
        <Empty loading>正在读取 configs/local/settings.yaml…</Empty>
      ) : (
        <form className="studio-settings-form" onSubmit={(e) => void handleSubmit(e)}>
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
                  placeholder="typesafe/jev-preview"
                  required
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
            <Button type="button" variant="ghost" size="sm" onClick={handleResetDefaults}>
              <RotateCcw size={13} />
              <span>恢复默认</span>
            </Button>
            <div className="studio-settings-actions-right">
              <Button type="button" variant="outline" size="sm" onClick={onClose}>
                取消
              </Button>
              <Button type="submit" size="sm" disabled={saving}>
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

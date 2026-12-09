import { useMemo, useState } from "react";
import { BookOpen, Bot, Cpu, GitBranch, Play, Server, Sliders, Sparkles, Zap } from "lucide-react";
import { Sparkline } from "@/components/charts/sparkline";
import { Button, ConfirmModal, Empty, Meter, Panel, SearchField, Segments, Stat, Tag, useToast } from "./ui";
import {
  postJson,
  useApiResource,
  type ClusterSnapshot,
  type DirectorStatusPayload,
  type EngineScorecard,
  type EvolutionProposalItem,
  type ResearchAgendaItem,
  type StrategyPolicy,
  type TelemetryPayload,
  type TimeWindow,
} from "./api";
import { fmtTime } from "./domain";

function shortTsLabel(iso?: string | null): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(5, 16);
  return `${String(d.getMonth() + 1).padStart(2, "0")}/${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function parseRsiAlert(raw: string): {
  label: string;
  body: string;
  tone: "amber" | "blue" | "red" | "neutral";
} {
  const m = raw.match(/^\[([^\]]+)\]\s*(.*)$/);
  const label = m ? m[1].trim() : "RSI 反馈";
  const body = m ? m[2].trim() : raw;
  let tone: "amber" | "blue" | "red" | "neutral" = "amber";
  if (label.includes("高边际ROI") || label.includes("欠探索")) tone = "blue";
  else if (label.includes("Token")) tone = "red";
  else if (label.includes("健康")) tone = "neutral";
  return { label, body, tone };
}

export function RsiComputeView({
  epoch,
  timeWindow = "24h",
  onOpenWiki,
  onOpenMemory,
}: {
  epoch: number;
  timeWindow?: TimeWindow;
  onOpenWiki?: (path: string) => void;
  onOpenMemory?: () => void;
}) {
  const toast = useToast();
  const [localEpoch, setLocalEpoch] = useState(0);
  const { data: tel, loading: telLoading } = useApiResource<TelemetryPayload>(
    `/api/flywheel/telemetry?window=${timeWindow}&bucket=auto`,
    15000,
    epoch + localEpoch,
  );
  const { data: cluster, loading: clusterLoading, error: clusterError, stale: clusterStale } = useApiResource<ClusterSnapshot>(
    "/api/flywheel/cluster",
    15000,
    epoch + localEpoch,
  );
  const poolProbeError = useMemo(() => {
    const errs: string[] = [];
    for (const p of cluster?.pools || []) {
      if (!p || typeof p !== "object") continue;
      const rec = p as Record<string, unknown>;
      if (String(rec.mode || "").toLowerCase() === "disabled") continue;
      const perr = typeof rec.probe_error === "string" ? rec.probe_error.trim() : "";
      if (perr) errs.push(`${String(rec.provider_id || rec.kind || "pool")}: ${perr}`);
    }
    return errs.length > 0 ? `pool probe_error (${errs.join("; ")})` : "";
  }, [cluster?.pools]);
  const payloadStale = Boolean(
    cluster?.stale ||
      cluster?.source === "compute_hub_cached" ||
      cluster?.source === "cached_snapshot" ||
      cluster?.hub_error ||
      poolProbeError,
  );
  const effectiveClusterStale = clusterStale || (Boolean(cluster) && payloadStale);
  const effectiveClusterError =
    clusterError ||
    (payloadStale ? String(cluster?.hub_error || poolProbeError || "算力中心当前返回缓存快照（实时查询未成功）") : "");
  const { data: policyData } = useApiResource<{ policy: StrategyPolicy; engines: EngineScorecard[] }>(
    "/api/evolution/policy",
    15000,
    epoch + localEpoch,
  );
  const { data: agendaData } = useApiResource<{ agendas: ResearchAgendaItem[] }>(
    "/api/evolution/agendas?status=all",
    15000,
    epoch + localEpoch,
  );
  const { data: archiveData } = useApiResource<{ archive: EvolutionProposalItem[] }>(
    "/api/evolution/archive",
    20000,
    epoch + localEpoch,
  );
  const { data: directorData } = useApiResource<DirectorStatusPayload>(
    "/api/director/status",
    10000,
    epoch + localEpoch,
  );
  const [updatingPolicy, setUpdatingPolicy] = useState(false);
  const [pendingNudge, setPendingNudge] = useState<number | null>(null);
  const [triggeringDirector, setTriggeringDirector] = useState(false);

  const policy = policyData?.policy;
  const engines = policyData?.engines || [];
  const agendas = agendaData?.agendas || [];
  const openAgendas = agendas.filter((a) => a.status === "OPEN");
  const archive = archiveData?.archive || [];
  const dirGate = directorData?.gate;
  const dirRuns = directorData?.runs || [];

  const handleTriggerDirector = async () => {
    setTriggeringDirector(true);
    try {
      const res = await postJson<{ started?: boolean; reason?: string }>("/api/director/trigger", { force: true });
      setLocalEpoch((n) => n + 1);
      toast(res.started ? "已异步唤醒一轮 Pi 科研复盘（不阻塞 GPU Worker）" : `未启动：${res.reason || "已有回合运行中"}`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "唤醒 Director 失败", true);
    } finally {
      setTriggeringDirector(false);
    }
  };

  const nudgeGenRatio = async (delta: number) => {
    if (!policy) return;
    setUpdatingPolicy(true);
    try {
      const next = Math.max(0.15, Math.min(0.8, Number((policy.gen_eval_slot_ratio + delta).toFixed(2))));
      const res = await postJson<{ applied?: boolean }>("/api/evolution/policy", {
        policy_patch: { gen_eval_slot_ratio: next },
        rationale: `Studio UI 调整 gen:eval 算力配比至 ${Math.round(next * 100)}:${Math.round((1 - next) * 100)}`,
      });
      setLocalEpoch((n) => n + 1);
      toast(res.applied ? `已更新 gen:eval 配比并记录可回滚快照` : `大幅调整已送入 Horon 待审队列`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "策略更新失败", true);
    } finally {
      setUpdatingPolicy(false);
      setPendingNudge(null);
    }
  };

  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [layout, setLayout] = useState("compact");

  const snaps = [...(tel?.snapshots || [])].reverse();
  const snapLabels = snaps.map((s) => shortTsLabel(s.window_end));
  const latest = snaps[snaps.length - 1];
  const trig = tel?.offline_triggers;

  const signals = [
    {
      label: "2h 滚动有效评测吞吐",
      val: latest ? `${latest.valid_eval_count} 次` : "—",
      series: snaps.map((s) => s.valid_eval_count),
      accent: "var(--primary)",
      invertDelta: false,
      fmt: (v: number) => `${Math.round(v)} 次`,
    },
    {
      label: "单评价 Token 消耗比",
      val: latest ? `${latest.tokens_per_eval}` : "—",
      series: snaps.map((s) => s.tokens_per_eval),
      accent: "var(--primary)",
      invertDelta: true,
      fmt: (v: number) => v.toFixed(0),
    },
    {
      label: "飞轮存储占用 (GB)",
      val: latest ? `${latest.disk_used_gb.toFixed(3)} GB` : "—",
      series: snaps.map((s) => s.disk_used_gb),
      accent: "var(--success)",
      invertDelta: true,
      fmt: (v: number) => `${v.toFixed(3)} GB`,
    },
    {
      label: "GPU 有效计算占比",
      val: latest ? `${(latest.gpu_useful_ratio * 100).toFixed(1)}%` : "—",
      series: snaps.map((s) => s.gpu_useful_ratio * 100),
      accent: "var(--success)",
      invertDelta: false,
      fmt: (v: number) => `${v.toFixed(1)}%`,
    },
    {
      label: "队列饥饿等待 (sec)",
      val: latest ? `${latest.queue_starve_sec.toFixed(1)}s` : "—",
      series: snaps.map((s) => s.queue_starve_sec),
      accent: "var(--warning)",
      invertDelta: true,
      fmt: (v: number) => `${v.toFixed(1)}s`,
    },
    {
      label: "SQLite 写入 P99 (ms)",
      val: latest ? `${latest.db_write_p99_ms.toFixed(2)} ms` : "—",
      series: snaps.map((s) => s.db_write_p99_ms),
      accent: "var(--primary)",
      invertDelta: true,
      fmt: (v: number) => `${v.toFixed(2)} ms`,
    },
  ].map((sig) => {
    const min = sig.series.length ? Math.min(...sig.series) : 0;
    const max = sig.series.length ? Math.max(...sig.series) : 0;
    const isFlat = sig.series.length >= 2 && Math.abs(max - min) < 1e-6;
    return { ...sig, min, max, isFlat };
  });

  const activeSignals = signals.filter((s) => !s.isFlat);
  const stableSignals = signals.filter((s) => s.isFlat);
  const timeSpanLabel =
    tel?.first_ts && tel?.last_ts
      ? `${shortTsLabel(tel.first_ts)} → ${shortTsLabel(tel.last_ts)}（${tel.total_raw ?? snaps.length} 采样 / 窗口 ${timeWindow}）`
      : `窗口 ${timeWindow}`;

  // Group flat Compute-Hub GPUs by node name, sorted by gpu_index (excluding 0-VRAM local CPU stubs when GPUs exist)
  const groupedNodes = useMemo(() => {
    const rawAll = cluster?.gpus || [];
    const hasRealGpu = rawAll.some((g) => Number(g.total_vram_gb || 0) > 0);
    const raw = hasRealGpu ? rawAll.filter((g) => Number(g.total_vram_gb || 0) > 0) : rawAll;
    const q = query.trim().toLowerCase();
    const map = new Map<string, { host: string; provider: string; gpus: any[] }>();
    for (const g of raw) {
      const host = String(g.node || g.host || "localhost");
      const name = String(g.gpu_name || g.name || "GPU");
      const st = String(g.disk_hold ? "DISK_HOLD" : g.status || "FREE");
      if (q && !`${host} ${name} ${st} ${g.provider_id || ""}`.toLowerCase().includes(q)) continue;
      if (filter === "idle" && !(st === "FREE" || st === "PARTIAL")) continue;
      const entry = map.get(host) || { host, provider: String(g.provider_id || "cluster"), gpus: [] };
      entry.gpus.push({ ...g, _status: st, _name: name });
      map.set(host, entry);
    }
    for (const entry of map.values()) {
      entry.gpus.sort((a, b) => Number(a.gpu_index ?? 0) - Number(b.gpu_index ?? 0));
    }
    return [...map.values()].sort((a, b) => a.host.localeCompare(b.host));
  }, [cluster, query, filter]);

  const allGpus = useMemo(() => {
    const rawAll = cluster?.gpus || [];
    const hasRealGpu = rawAll.some((g) => Number(g.total_vram_gb || 0) > 0);
    return hasRealGpu ? rawAll.filter((g) => Number(g.total_vram_gb || 0) > 0) : rawAll;
  }, [cluster]);
  const freeOrPartial = allGpus.filter((g) => !g.disk_hold && (g.status === "FREE" || g.status === "PARTIAL")).length;
  const leased = allGpus.filter((g) => {
    const unc = Number(g.uncertain_leases || 0);
    const run = g.running_leases != null ? Number(g.running_leases) : Math.max(0, Number(g.active_leases || 0) - unc);
    return run > 0;
  }).length;
  const uncertainCards = allGpus.filter((g) => Number(g.uncertain_leases || 0) > 0).length;

  return (
    <div className="fw-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">RSI EVOLUTION &amp; COMPUTE CLUSTER</div>
          <h1>自进化 RSI 与算力集群</h1>
          <p>
            L3a 在线数值校准 · L3b Git Worktree 沙盒代码演化（不可变裁判锁）· Compute-Hub 实时 GPU 矩阵
          </p>
        </div>
        <div className="actions">
          <Tag color={cluster?.hub_reachable ? "green" : "amber"}>
            Compute-Hub: {cluster?.hub_reachable ? "在线托管" : cluster?.source || "离线"}
          </Tag>
          <Tag color={trig?.should_trigger ? "amber" : "green"}>
            L3b 守卫: {trig?.should_trigger ? "达到触发阈值" : trig?.reason || "HEALTHY"}
          </Tag>
        </div>
      </div>

      {/* Windowed Interactive RSI Sparkline Grid + Flat-Signal Collapse Bar */}
      <div className="fw-telemetry-header mono">
        <span>遥测跨度：{timeSpanLabel}</span>
        {stableSignals.length > 0 && (
          <div className="fw-stable-pills">
            {stableSignals.map((s) => (
              <Tag key={s.label} color="green">
                稳定 · {s.label}: {s.val}
              </Tag>
            ))}
          </div>
        )}
      </div>

      <section
        className={
          "fw-spark-grid" +
          ((activeSignals.length || signals.length) === 2 || (activeSignals.length || signals.length) === 4
            ? " is-two-col"
            : "")
        }
        aria-label="自主进化反馈指标"
      >
        {(activeSignals.length > 0 ? activeSignals : signals).map((sig) => (
          <Panel key={sig.label} className="fw-spark-card">
            <div className="fw-kpi-head">
              <span>{sig.label}</span>
              {sig.series.length >= 2 && (
                <span className="mono fw-spark-bounds">
                  {sig.fmt(sig.min)} – {sig.fmt(sig.max)}
                </span>
              )}
            </div>
            <div className="fw-kpi-val mono">{sig.val}</div>
            {sig.series.length >= 2 ? (
              <Sparkline
                data={sig.series}
                labels={snapLabels}
                label={sig.label}
                variant="area"
                height={42}
                color={sig.accent}
                showDelta
                invertDelta={sig.invertDelta}
                interactive
                formatValue={sig.fmt}
              />
            ) : (
              <div className="fw-spark-empty">采样累积中</div>
            )}
          </Panel>
        ))}
      </section>

      {/* Event-Driven Research Director Autopilot & Audit Trail */}
      <Panel
        title="自主科研主脑（Director Autopilot）RSI 事件驱动与透明审计"
        subtitle="世界状态新颖性唤醒 · RSI 探索效率与防冗余自省反馈 · 单飞异步不阻塞 GPU Worker · Horon Post-Commit + Rollback"
        action={
          <div className="actions">
            {dirGate && (
              <Tag color={dirGate.enabled ? "green" : "neutral"}>
                {dirGate.enabled ? "自动唤醒：开启" : "自动唤醒：暂停（⚙️ 设置可开）"}
              </Tag>
            )}
            <Button
              size="sm"
              variant="outline"
              disabled={triggeringDirector || dirGate?.block_reason === "ALREADY_RUNNING"}
              onClick={() => void handleTriggerDirector()}
            >
              <Play size={13} />
              <span>{dirGate?.block_reason === "ALREADY_RUNNING" ? "复盘进行中…" : "立即唤醒一轮复盘"}</span>
            </Button>
          </div>
        }
      >
        {dirGate && (
          <>
            <div className="delivery-cost-pills" style={{ marginBottom: dirGate.rsi_alerts?.length || dirRuns.length ? 10 : 0 }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <Bot size={12} />
                <span>
                  闸门状态: <b className="mono">{dirGate.should_wake ? `READY (${dirGate.trigger_reason})` : dirGate.block_reason || "IDLE"}</b>
                </span>
              </span>
              <span>
                24h 唤醒: <b className="mono">{dirGate.metrics.runs_24h} / {dirGate.metrics.max_runs_per_day > 0 ? dirGate.metrics.max_runs_per_day : "∞"}</b>
              </span>
              <span>
                24h Token: <b className="mono">{dirGate.metrics.tokens_24h.toLocaleString()}</b>
              </span>
              <span>
                空闲卡 / 空置靶点: <b className="mono">{dirGate.metrics.free_eligible_gpus} GPU / {dirGate.metrics.idle_targets.length} 靶点</b>
              </span>
              <span>
                新增评价水位: <b className="mono">{dirGate.metrics.new_evals_since_watermark} / {dirGate.metrics.min_new_evals}</b>
              </span>
              <span>
                节拍:{" "}
                <b className="mono">
                  {dirGate.metrics.cooldown_remaining_min > 0
                    ? `退避/冷却 ${dirGate.metrics.cooldown_remaining_min}m`
                    : dirGate.metrics.cooldown_minutes === 0
                      ? "RSI 事件驱动 (0m)"
                      : `${dirGate.metrics.cooldown_minutes}m`}
                </b>
              </span>
            </div>
            {dirGate.rsi_alerts && dirGate.rsi_alerts.length > 0 && (
              <div className="director-rsi-box" style={{ marginBottom: dirRuns.length ? 14 : 0 }}>
                <div className="director-rsi-head">
                  <span className="director-rsi-title">
                    <Sparkles size={13} />
                    <span>RSI 探索效率与防冗余自省</span>
                  </span>
                  <span className="director-rsi-meta">
                    已同步注入 Director 简报 · Horon 传感器
                  </span>
                </div>
                <div className="director-rsi-list">
                  {dirGate.rsi_alerts.slice(0, 4).map((al, i) => {
                    const parsed = parseRsiAlert(al);
                    return (
                      <div key={i} className="director-rsi-item">
                        <div className="director-rsi-badge">
                          <Tag color={parsed.tone}>{parsed.label}</Tag>
                        </div>
                        <div className="director-rsi-body">{parsed.body}</div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        )}
        {!dirRuns.length ? (
          <Empty>暂无 Director 唤醒记录（点击右上角「立即唤醒一轮复盘」或在 ⚙️ 设置中开启事件驱动自动唤醒）</Empty>
        ) : (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>状态</th>
                  <th>触发原因</th>
                  <th>一句话科研结论</th>
                  <th>实际产出</th>
                  <th className="num">Token / 耗时</th>
                  <th className="num">时间</th>
                </tr>
              </thead>
              <tbody>
                {dirRuns.slice(0, 8).map((r) => {
                  const acts = r.actions || {};
                  const parts: string[] = [];
                  if (acts.new_arms?.length) parts.push(`+${acts.new_arms.length} 臂`);
                  if (acts.touched_wiki?.length) parts.push(`${acts.touched_wiki.length} Wiki`);
                  if (acts.concepts_delta) parts.push(`${acts.concepts_delta > 0 ? "+" : ""}${acts.concepts_delta} 记忆`);
                  if (acts.agendas_closed) parts.push(`结单 ${acts.agendas_closed} 议程`);
                  return (
                    <tr key={r.run_id}>
                      <td>
                        <Tag status={r.status} />
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>{r.trigger_reason}</td>
                      <td>{r.conclusion || "—"}</td>
                      <td className="mono" style={{ fontSize: 11, color: "var(--muted-foreground)" }}>
                        {parts.length ? parts.join(" · ") : "只读巡检"}
                      </td>
                      <td className="num mono" style={{ fontSize: 11 }}>
                        {r.tokens_total > 0 ? r.tokens_total.toLocaleString() : "—"} / {r.duration_sec.toFixed(0)}s
                      </td>
                      <td className="num mono" style={{ fontSize: 11 }}>{fmtTime(r.started_at)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="动态策略与 Gen:Eval 算力配比（E1 自适应控制）"
        subtitle="按队列负载与多引擎收益动态分配生成槽位 vs 官方裁判槽位（单侧空载时自动让渡零空转；所有变更自动留 Review 快照）"
        action={
          policy && (
            <div className="actions">
              <Button variant="outline" size="sm" disabled={updatingPolicy} onClick={() => setPendingNudge(-0.1)}>
                <Sliders size={13} />
                <span>偏重评价 (-10%)</span>
              </Button>
              <Button variant="outline" size="sm" disabled={updatingPolicy} onClick={() => setPendingNudge(0.1)}>
                <Sparkles size={13} />
                <span>偏重生成 (+10%)</span>
              </Button>
            </div>
          )
        }
      >
        {policy ? (
          <div className="rsi-policy-box">
            <div className="rsi-ratio-header">
              <span>
                生成优化槽位 <strong className="mono">{Math.round(policy.gen_eval_slot_ratio * 100)}%</strong>
              </span>
              <span className="mono" style={{ color: "var(--muted-foreground)", fontSize: 11.5 }}>
                探索占比 {Math.round(policy.explore_share * 100)}% · UCB c={policy.ucb_c} · 噪声带 {policy.noise_band}
              </span>
              <span>
                ESMFold2 裁判槽位 <strong className="mono">{Math.round((1 - policy.gen_eval_slot_ratio) * 100)}%</strong>
              </span>
            </div>
            <div className="rsi-ratio-bar">
              <div className="rsi-ratio-gen" style={{ width: `${Math.round(policy.gen_eval_slot_ratio * 100)}%` }} />
              <div className="rsi-ratio-eval" style={{ width: `${Math.round((1 - policy.gen_eval_slot_ratio) * 100)}%` }} />
            </div>
          </div>
        ) : (
          <Empty>正在读取动态策略…</Empty>
        )}
      </Panel>

      <Panel
        title="统一多模型生成器画像（EngineRegistry）"
        subtitle="RFD4 / Local CDR / BindCraft2 / PPIFlow / PointPolish 统一纳入多臂 Bandit 权重与实证效率追踪"
      >
        {engines.length === 0 ? (
          <Empty>暂无引擎统计</Empty>
        ) : (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>引擎模式</th>
                  <th>类型</th>
                  <th>策略权重</th>
                  <th>活跃臂</th>
                  <th>唯一序列 / 预测数</th>
                  <th>强命中率 (≥0.55)</th>
                  <th>序列均分 / 最高</th>
                  <th>失败签名率</th>
                  <th>GPU·h</th>
                </tr>
              </thead>
              <tbody>
                {engines.map((eg) => {
                  const uniq = eg.unique_sequences ?? eg.candidates;
                  const scored = eg.scored_sequences ?? uniq;
                  const strong = eg.strong_sequences ?? eg.strong_hits;
                  const ratePct =
                    eg.strong_hit_rate != null
                      ? Math.round(eg.strong_hit_rate * 100)
                      : scored > 0
                        ? Math.round((strong / scored) * 100)
                        : 0;
                  return (
                    <tr key={eg.mode}>
                      <td>
                        <strong>{eg.display_name}</strong>
                        <div className="mono" style={{ fontSize: 11, color: "var(--muted-foreground)" }}>{eg.mode}</div>
                      </td>
                      <td>
                        <Tag color={eg.compute_stage === "gen" ? "blue" : "green"}>
                          {eg.compute_stage === "gen" ? "GPU 生成" : "CPU 变异+裁判"}
                        </Tag>
                      </td>
                      <td className="mono">
                        <strong>{(policy?.engine_weights?.[eg.mode] ?? 1).toFixed(2)}×</strong>
                      </td>
                      <td className="mono">{eg.active_arms} / {eg.total_arms}</td>
                      <td className="mono" title={`原始候选行 ${eg.candidates} · 预测行 ${eg.predictions}`}>
                        {uniq} / {eg.predictions}
                      </td>
                      <td className="mono" title={`至少 1 个官方 seed ≥0.55 的唯一序列 / 已评分唯一序列（5s 强命中 ${eg.verified_floor_sequences ?? 0}）`}>
                        {scored > 0 ? `${ratePct}% (${strong}/${scored})` : "—"}
                      </td>
                      <td className="mono">
                        {eg.avg_ipsae != null ? eg.avg_ipsae.toFixed(3) : "—"} / {eg.max_ipsae != null ? eg.max_ipsae.toFixed(3) : "—"}
                      </td>
                      <td className="mono">{(eg.fail_sig_rate * 100).toFixed(0)}%</td>
                      <td className="mono">{eg.gpu_hours.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title={`Horon 策略神经元研究议程 (${openAgendas.length} 待处理)`}
        subtitle="当 Horon Sensor 捕获停滞、表位失联暴发或队列失衡并点亮 Trigger 神经元时自动产出定向调研/切模型议程"
        action={
          onOpenMemory && (
            <Button variant="outline" size="sm" onClick={onOpenMemory}>
              <Zap size={13} />
              <span>前往 Review Commit 审核</span>
            </Button>
          )
        }
      >
        {agendas.length === 0 ? (
          <Empty>当前无待处理策略议程（所有赛道运行平稳；当主力精修臂连续 2 轮撞 0.008 天花板或出现表位失联暴发时自动触发）</Empty>
        ) : (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>议程类型</th>
                  <th>靶点</th>
                  <th>触发神经元</th>
                  <th>建议研究动作</th>
                  <th>状态</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {agendas.map((ag) => (
                  <tr key={ag.agenda_id}>
                    <td><Tag color="blue">{ag.agenda_type}</Tag></td>
                    <td><strong>{ag.target_id || "GLOBAL"}</strong></td>
                    <td className="mono">{ag.source_concept}</td>
                    <td>{ag.summary}</td>
                    <td><Tag status={ag.status} /></td>
                    <td>
                      {ag.wiki_ref && onOpenWiki && (
                        <Button variant="ghost" size="sm" onClick={() => onOpenWiki(ag.wiki_ref!)}>
                          <BookOpen size={12} />
                          <span>Wiki</span>
                        </Button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="L3b 离线沙盒演进档案库（DGM Evolution Archive）"
        subtitle="锁定 src/science/scoring/esmfold2_runner.py、metrics.py 与 submit_gate.py 不可篡改；Gate A + Gate B 双通后进入人工 Review Commit 队列"
      >
        <div className="fw-trigger-row" style={{ marginBottom: archive.length ? 12 : 0 }}>
          <Tag color={trig?.should_trigger ? "amber" : "green"}>
            {trig?.should_trigger ? "建议启动 L3b Worktree 沙盒" : "当前系统稳态运行"}
          </Tag>
          <span className="mono">遥测窗口: {snaps.length} · 演进档案: {archive.length} 条</span>
          {(trig?.triggers || []).length > 0 ? (
            <span>触发依据: {trig!.triggers!.join(" · ")}</span>
          ) : (
            <span className="fw-subcell">GPU 有效率、队列饥饿与磁盘水位均处于健康区间</span>
          )}
        </div>
        {archive.length > 0 && (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>提案 ID</th>
                  <th>类别</th>
                  <th>假设与目标</th>
                  <th>改动文件</th>
                  <th>门禁 A/B</th>
                  <th>状态</th>
                  <th>报告</th>
                </tr>
              </thead>
              <tbody>
                {archive.map((ar) => (
                  <tr key={ar.proposal_id}>
                    <td className="mono"><GitBranch size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />{ar.proposal_id}</td>
                    <td><Tag color="blue">{ar.category}</Tag></td>
                    <td>{ar.hypothesis}</td>
                    <td className="mono">{ar.changed_files.join(", ") || "—"}</td>
                    <td className="mono">{ar.gate_a_pass ? "A✓" : "A×"} / {ar.gate_b_pass ? "B✓" : "B×"}</td>
                    <td><Tag status={ar.status} /></td>
                    <td>
                      {ar.wiki_ref && onOpenWiki ? (
                        <Button variant="ghost" size="sm" onClick={() => onOpenWiki(ar.wiki_ref!)}>
                          <BookOpen size={12} />
                          <span>提案</span>
                        </Button>
                      ) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* RSI Audit Table */}
      <Panel title="RSI 进化事件审计日志" subtitle="记录每次 L3a 自动参数校准与 L3b 沙盒变体评测的前后对照">
        {telLoading && !tel ? (
          <Empty loading>正在加载 RSI 审计日志…</Empty>
        ) : !tel?.events?.length ? (
          <Empty>暂无 RSI 调整记录（运行 pdesign rsi online 或在 Pi 中调用 rsi_online_step 后自动记账）</Empty>
        ) : (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>层级</th>
                  <th>靶点</th>
                  <th>触发指标</th>
                  <th>变更前</th>
                  <th>变更后</th>
                  <th>状态</th>
                  <th>时间</th>
                </tr>
              </thead>
              <tbody>
                {tel.events.map((ev) => (
                  <tr key={ev.event_id}>
                    <td className="mono">#{ev.event_id}</td>
                    <td><Tag color={ev.layer === "L3b" ? "blue" : "green"}>{ev.layer}</Tag></td>
                    <td><strong>{ev.target_id || "GLOBAL"}</strong></td>
                    <td className="mono">{ev.trigger_metric}</td>
                    <td className="mono fw-json-cell">{ev.before_json}</td>
                    <td className="mono fw-json-cell">{ev.after_json}</td>
                    <td><Tag color={ev.verification_status === "APPLIED" ? "green" : "amber"}>{ev.verification_status}</Tag></td>
                    <td className="mono">{fmtTime(ev.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Original Compute Cluster Section */}
      <div className="section-heading">
        <div>
          <h2>
            算力集群矩阵 <span className="light-label">来自 Compute-Hub 的实时只读节点与显存视图</span>
          </h2>
        </div>
      </div>

      <div className="overview-stats">
        <Stat label="已观测节点" value={groupedNodes.length} />
        <Stat label="GPU 总卡数" value={allGpus.length} />
        <Stat label="可用 (FREE / PARTIAL)" value={freeOrPartial} note="可直接派发 ESMFold2 / RFD4 作业" />
        <Stat
          label="活跃租约卡"
          value={leased}
          note={uncertainCards > 0 ? `算力池 ${(cluster?.pools || []).length} 个 · 含 ${uncertainCards} 卡异常租约` : `算力池 ${(cluster?.pools || []).length} 个`}
        />
      </div>

      <div className="filter-row">
        <SearchField value={query} onChange={setQuery} placeholder="搜索节点或 GPU 型号" />
        <Segments
          value={filter}
          onChange={setFilter}
          ariaLabel="资源状态筛选"
          items={[
            ["all", "全部资源"],
            ["idle", "可调度 / 空闲"],
          ]}
        />
        <Segments
          value={layout}
          onChange={setLayout}
          ariaLabel="矩阵视图切换"
          items={[
            ["compact", "紧凑矩阵"],
            ["cards", "详细卡片"],
          ]}
        />
      </div>

      <Panel
        title="节点资源矩阵"
        subtitle="按物理节点分组展示实时显存占用、GPU 利用率与租约状态"
        action={effectiveClusterError ? <Tag color="amber">{effectiveClusterStale ? "缓存快照 · 已过期" : "集群读取失败"}</Tag> : undefined}
      >
        {effectiveClusterError && (
          <div className="connection-note" role="status" style={{ marginBottom: 12 }}>
            <Tag color="amber">{effectiveClusterStale ? "缓存可能过期 (STALE)" : "集群读取异常"}</Tag>
            <span>
              {effectiveClusterStale
                ? `算力集群刷新失败，当前展示为缓存快照（以下 GPU 状态可能已过期）：${effectiveClusterError}`
                : `算力集群读取失败：${effectiveClusterError}`}
            </span>
          </div>
        )}
        {clusterLoading && !cluster ? (
          <Empty loading>正在读取 Compute-Hub GPU 矩阵…</Empty>
        ) : !groupedNodes.length ? (
          <Empty>暂无匹配的 GPU 资源（请确认本机 compute-hub 守护进程在线）</Empty>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 18 }}>
            {groupedNodes.map(({ host, provider, gpus }) => {
              const totalGb = gpus.reduce((s, g) => s + Number(g.total_vram_gb || 0), 0);
              const freeGb = gpus.reduce((s, g) => s + Number(g.free_vram_gb || 0), 0);
              const usedGb = Math.max(0, totalGb - freeGb);
              return (
                <div className="node-section" key={host}>
                  <div className="node-heading">
                    <Server size={16} />
                    <strong>{host}</strong>
                    <Tag color="blue">{provider}</Tag>
                    <small className="mono">
                      {gpus.length} 卡 · {Math.round(usedGb)} / {Math.round(totalGb)} GB 已用
                    </small>
                  </div>
                  <div className={layout === "compact" ? "gpu-compact-grid" : "gpu-grid"} role="list">
                    {gpus.map((g, i) => {
                      const idx = g.gpu_index ?? i;
                      const tot = Number(g.total_vram_gb || 0);
                      const free = Number(g.free_vram_gb || 0);
                      const used = Math.max(0, tot - free);
                      const pct = tot > 0 ? Math.round((used / tot) * 100) : 0;
                      const stLower = g._status.toLowerCase();
                      const uncertainLeases = Number(g.uncertain_leases || 0);
                      const runningLeases =
                        g.running_leases != null
                          ? Number(g.running_leases)
                          : Math.max(0, Number(g.active_leases || 0) - uncertainLeases);
                      const tileCls = runningLeases > 0 ? " project" : uncertainLeases > 0 ? " uncertain" : "";
                      const leaseSummary =
                        runningLeases > 0 && uncertainLeases > 0
                          ? `${runningLeases}活跃/${uncertainLeases}异常`
                          : runningLeases > 0
                            ? `${runningLeases}租约`
                            : uncertainLeases > 0
                              ? `${uncertainLeases}异常租约`
                              : g._status;
                      if (layout === "compact") {
                        return (
                          <div
                            key={g.gpu_uuid || idx}
                            role="listitem"
                            className={`gpu-tile fw-gpu-${stLower}${tileCls}`}
                          >
                            <div className="gpu-tile-top">
                              <span>G{idx}</span>
                              <span className={`gpu-state-dot is-${stLower}`} title={g._status} />
                              <strong>{g.util_pct ?? "—"}%</strong>
                            </div>
                            <div className="gpu-tile-bar">
                              <i style={{ width: `${Math.min(100, pct)}%` }} />
                            </div>
                            <small className="mono">
                              {used.toFixed(0)}/{tot.toFixed(0)}G · {leaseSummary}
                            </small>
                          </div>
                        );
                      }
                      return (
                        <div
                          key={g.gpu_uuid || idx}
                          role="listitem"
                          className={`gpu-card fw-gpu-${stLower}${tileCls}`}
                        >
                          <div>
                            <Cpu size={18} />
                            <strong>GPU {idx}</strong>
                            <Tag color={g._status === "FREE" ? "green" : g._status === "PARTIAL" ? "blue" : "amber"}>
                              {g._status}
                            </Tag>
                            {uncertainLeases > 0 && (
                              <Tag color="amber">UNCERTAIN ×{uncertainLeases}</Tag>
                            )}
                            <b>
                              {g.util_pct ?? "—"}
                              <small>%</small>
                            </b>
                          </div>
                          <p>{g._name}</p>
                          <Meter label="显存 GB" value={Math.round(used)} max={Math.max(1, Math.round(tot))} />
                          <small className="mono">
                            空闲 {free.toFixed(1)} GB · 活跃租约 {runningLeases}
                            {uncertainLeases > 0 ? ` · 异常租约 ${uncertainLeases}` : ""}
                          </small>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>

      <ConfirmModal
        open={pendingNudge !== null && Boolean(policy)}
        title="确认调整 Gen:Eval 算力槽位配比"
        busy={updatingPolicy}
        confirmLabel="确认更新策略"
        message={
          policy && pendingNudge !== null ? (
            <>
              将生成槽位占比从{" "}
              <strong className="mono">{Math.round(policy.gen_eval_slot_ratio * 100)}%</strong>{" "}
              调整为{" "}
              <strong className="mono">
                {Math.round(Math.max(0.15, Math.min(0.8, policy.gen_eval_slot_ratio + pendingNudge)) * 100)}%
              </strong>
              ？此变更会自动写入 Horon Post-Commit 快照，随时可一键回滚。
            </>
          ) : null
        }
        onCancel={() => setPendingNudge(null)}
        onConfirm={() => {
          if (pendingNudge !== null) void nudgeGenRatio(pendingNudge);
        }}
      />
    </div>
  );
}

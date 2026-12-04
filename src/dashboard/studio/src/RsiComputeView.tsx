import { useId, useMemo, useState } from "react";
import { BookOpen, Bot, Cpu, GitBranch, Play, Server, Sliders, Sparkles, Zap } from "lucide-react";
import { Button, Empty, Meter, Panel, SearchField, Segments, Stat, Tag, useToast } from "./ui";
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
} from "./api";
import { fmtTime } from "./domain";

function MiniSparkline({ values, accent }: { values: number[]; accent?: string }) {
  const gradId = useId();
  if (values.length < 2) return <div className="fw-spark-empty">采样累积中</div>;
  const w = 160;
  const h = 36;
  const pad = 4;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const coords = values.map((v, i) => ({
    x: (i / (values.length - 1)) * w,
    y: h - pad - ((v - min) / span) * (h - pad * 2),
  }));
  const pts = coords.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const area = `M 0 ${h} L ${coords.map((p) => `${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" L ")} L ${w} ${h} Z`;
  const last = coords[coords.length - 1];
  return (
    <svg className="fw-spark" viewBox={`0 0 ${w} ${h}`} style={accent ? { color: accent } : undefined} aria-hidden="true">
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="currentColor" stopOpacity="0.24" />
          <stop offset="100%" stopColor="currentColor" stopOpacity="0.0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${gradId})`} />
      <polyline fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" points={pts} />
      <circle cx={last.x} cy={last.y} r="2.5" fill="currentColor" />
    </svg>
  );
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
  onOpenWiki,
  onOpenMemory,
}: {
  epoch: number;
  onOpenWiki?: (path: string) => void;
  onOpenMemory?: () => void;
}) {
  const toast = useToast();
  const [localEpoch, setLocalEpoch] = useState(0);
  const { data: tel, loading: telLoading } = useApiResource<TelemetryPayload>("/api/flywheel/telemetry", 15000, epoch + localEpoch);
  const { data: cluster, loading: clusterLoading } = useApiResource<ClusterSnapshot>("/api/flywheel/cluster", 15000, epoch + localEpoch);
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
      toast(err instanceof Error ? err.message : "唤醒 Director 失败");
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
      toast(err instanceof Error ? err.message : "策略更新失败");
    } finally {
      setUpdatingPolicy(false);
    }
  };

  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState("all");
  const [layout, setLayout] = useState("compact");

  const snaps = [...(tel?.snapshots || [])].reverse();
  const latest = snaps[snaps.length - 1];
  const trig = tel?.offline_triggers;

  const signals = [
    {
      label: "GPU 有效计算占比",
      val: latest ? `${(latest.gpu_useful_ratio * 100).toFixed(1)}%` : "—",
      series: snaps.map((s) => s.gpu_useful_ratio * 100),
      accent: "var(--success)",
    },
    {
      label: "队列饥饿等待 (sec)",
      val: latest ? `${latest.queue_starve_sec.toFixed(1)}s` : "—",
      series: snaps.map((s) => s.queue_starve_sec),
      accent: "var(--warning)",
    },
    {
      label: "单评价 Token 消耗比",
      val: latest ? `${latest.tokens_per_eval}` : "—",
      series: snaps.map((s) => s.tokens_per_eval),
      accent: "var(--primary)",
    },
    {
      label: "飞轮存储占用 (GB)",
      val: latest ? `${latest.disk_used_gb.toFixed(3)} GB` : "—",
      series: snaps.map((s) => s.disk_used_gb),
      accent: "var(--success)",
    },
    {
      label: "SQLite 写入 P99 (ms)",
      val: latest ? `${latest.db_write_p99_ms.toFixed(2)} ms` : "—",
      series: snaps.map((s) => s.db_write_p99_ms),
      accent: "var(--primary)",
    },
  ];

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
  const leased = allGpus.filter((g) => Number(g.active_leases || 0) > 0).length;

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

      {/* Original RSI Sparkline Grid */}
      <section className="fw-spark-grid" aria-label="自主进化反馈指标">
        {signals.map((sig) => (
          <Panel key={sig.label} className="fw-spark-card">
            <div className="fw-kpi-head">
              <span>{sig.label}</span>
            </div>
            <div className="fw-kpi-val mono">{sig.val}</div>
            <MiniSparkline values={sig.series} accent={sig.accent} />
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
              <Button variant="outline" size="sm" disabled={updatingPolicy} onClick={() => void nudgeGenRatio(-0.1)}>
                <Sliders size={13} />
                <span>偏重评价 (-10%)</span>
              </Button>
              <Button variant="outline" size="sm" disabled={updatingPolicy} onClick={() => void nudgeGenRatio(0.1)}>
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
                  <th>候选 / 强命中</th>
                  <th>均值 / 最高 ipSAE</th>
                  <th>失败签名率</th>
                  <th>GPU·h</th>
                </tr>
              </thead>
              <tbody>
                {engines.map((eg) => (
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
                    <td className="mono">{eg.candidates} / {eg.strong_hits}</td>
                    <td className="mono">
                      {eg.avg_ipsae != null ? eg.avg_ipsae.toFixed(3) : "—"} / {eg.max_ipsae != null ? eg.max_ipsae.toFixed(3) : "—"}
                    </td>
                    <td className="mono">{(eg.fail_sig_rate * 100).toFixed(0)}%</td>
                    <td className="mono">{eg.gpu_hours.toFixed(2)}</td>
                  </tr>
                ))}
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
        <Stat label="活跃租约卡" value={leased} note={`算力池 ${(cluster?.pools || []).length} 个`} />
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

      <Panel title="节点资源矩阵" subtitle="按物理节点分组展示实时显存占用、GPU 利用率与租约状态">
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
                  <div className={layout === "compact" ? "gpu-compact-grid" : "gpu-grid"}>
                    {gpus.map((g, i) => {
                      const idx = g.gpu_index ?? i;
                      const tot = Number(g.total_vram_gb || 0);
                      const free = Number(g.free_vram_gb || 0);
                      const used = Math.max(0, tot - free);
                      const pct = tot > 0 ? Math.round((used / tot) * 100) : 0;
                      const stLower = g._status.toLowerCase();
                      const leases = Number(g.active_leases || 0);
                      if (layout === "compact") {
                        return (
                          <Button
                            key={g.gpu_uuid || idx}
                            variant="ghost"
                            className={`gpu-tile fw-gpu-${stLower}${leases > 0 ? " project" : ""}`}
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
                              {used.toFixed(0)}/{tot.toFixed(0)}G · {leases ? `${leases}租约` : g._status}
                            </small>
                          </Button>
                        );
                      }
                      return (
                        <Button
                          key={g.gpu_uuid || idx}
                          variant="ghost"
                          className={`gpu-card fw-gpu-${stLower}${leases > 0 ? " project" : ""}`}
                        >
                          <div>
                            <Cpu size={18} />
                            <strong>GPU {idx}</strong>
                            <Tag color={g._status === "FREE" ? "green" : g._status === "PARTIAL" ? "blue" : "amber"}>
                              {g._status}
                            </Tag>
                            <b>
                              {g.util_pct ?? "—"}
                              <small>%</small>
                            </b>
                          </div>
                          <p>{g._name}</p>
                          <Meter label="显存 GB" value={Math.round(used)} max={Math.max(1, Math.round(tot))} />
                          <small className="mono">
                            空闲 {free.toFixed(1)} GB · 租约 {leases}
                          </small>
                        </Button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </Panel>
    </div>
  );
}

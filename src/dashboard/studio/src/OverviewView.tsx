import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Bot,
  BrainCircuit,
  ChevronDown,
  ChevronRight,
  Cpu,
  Expand,
  HardDrive,
  HelpCircle,
  Minus,
  Plus,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { Sparkline } from "@/components/charts/sparkline";
import { Button, Choice, Empty, IconButton, Panel, Segments, Tag } from "./ui";
import {
  useApiResource,
  type ChangesPayload,
  type ClusterSnapshot,
  type EliteRow,
  type EngineScorecard,
  type FlywheelArm,
  type FlywheelOverview,
  type MemoryOverview,
  type ProgressPayload,
  type StrategyPolicy,
  type TargetSummary,
  type TimeWindow,
} from "./api";
import { fmtDelta, fmtRelativeAgo, fmtScore, fmtTime, middleEllipsis, shortJobKind, tone } from "./domain";
import { TopologyLinks, type TargetActivity } from "./TopologyLinks";
import { TargetCard } from "./components/TargetCard";
import { RecentChangesFeed } from "./components/RecentChangesFeed";

function isRefereeEvalJob(kind?: string | null): boolean {
  const k = String(kind || "").toUpperCase();
  return k.includes("ESMFOLD") || k.includes("STABILITY") || k.includes("SCORE") || k.includes("EVAL");
}

export function OverviewView({
  overview,
  loading,
  epoch,
  timeWindow = "24h",
  onSelectTarget,
  onOpenMemory,
  onOpenCluster,
}: {
  overview: FlywheelOverview | null;
  loading: boolean;
  epoch: number;
  timeWindow?: TimeWindow;
  onSelectTarget: (targetId: string, candidateId?: string) => void;
  onOpenMemory: () => void;
  onOpenCluster: () => void;
}) {
  const targets = overview?.targets || [];
  const [focusedTarget, setFocusedTarget] = useState<string>("");
  const [topoMode, setTopoMode] = useState<"map" | "cards">("map");
  const [zoom, setZoom] = useState(1);
  const [expanded, setExpanded] = useState(false);
  const [eliteTarget, setEliteTarget] = useState("EGFR");
  const [showAllElites, setShowAllElites] = useState(false);
  const [showArchTip, setShowArchTip] = useState(false);
  const [expandedJob, setExpandedJob] = useState<string | null>(null);
  const canvasRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const activeEliteTarget = useMemo(() => {
    if (targets.some((t) => t.target_id === eliteTarget)) return eliteTarget;
    return targets[0]?.target_id || "EGFR";
  }, [targets, eliteTarget]);

  const { data: elitesData, loading: elitesLoading } = useApiResource<{ target_id: string; elites: EliteRow[] }>(
    overview ? `/api/flywheel/elites?target=${encodeURIComponent(activeEliteTarget)}` : null,
    15000,
    epoch,
  );
  const { data: armsData } = useApiResource<{ arms: FlywheelArm[] }>("/api/flywheel/arms", 15000, epoch);
  const { data: clusterData } = useApiResource<ClusterSnapshot>("/api/flywheel/cluster", 20000, epoch);
  const { data: memData } = useApiResource<MemoryOverview>("/api/memory/overview", 20000, epoch);
  const { data: policyData } = useApiResource<{ policy: StrategyPolicy; engines: EngineScorecard[] }>(
    "/api/evolution/policy",
    20000,
    epoch,
  );
  const { data: progData } = useApiResource<ProgressPayload>(
    `/api/flywheel/progress?window=${timeWindow}`,
    20000,
    epoch,
  );
  const { data: changesData, loading: changesLoading } = useApiResource<ChangesPayload>(
    `/api/flywheel/changes?window=${timeWindow}&limit=25`,
    20000,
    epoch,
  );

  const progByTarget = useMemo(() => {
    const m = new Map<string, ProgressPayload["targets"][number]>();
    for (const row of progData?.targets || []) m.set(row.target_id, row);
    return m;
  }, [progData]);

  const engineCount = policyData?.engines?.length;

  const realGpus = useMemo(() => {
    const raw = clusterData?.gpus || [];
    const hasGpu = raw.some((g) => Number(g.total_vram_gb || 0) > 0);
    return hasGpu ? raw.filter((g) => Number(g.total_vram_gb || 0) > 0) : raw;
  }, [clusterData]);

  const { targetActivity, computeTotals } = useMemo(() => {
    const map: Record<string, TargetActivity> = {};
    const totals = { genRunning: 0, genQueued: 0, evalRunning: 0, evalQueued: 0 };
    const guardTargets = new Set(
      (memData?.concepts || [])
        .filter((c) => c.role === "guard" && c.status === "active" && c.target_id)
        .map((c) => String(c.target_id)),
    );
    for (const t of targets) {
      map[t.target_id] = {
        activeArms: t.active_arms || 0,
        runningJobs: 0,
        queuedJobs: 0,
        genRunning: 0,
        genQueued: 0,
        evalRunning: 0,
        evalQueued: 0,
        hasGuard: guardTargets.has(t.target_id),
        hasPredictions: (t.best_single ?? t.best_floor) != null,
        hasL0: (t.l0_count ?? t.with_cif ?? 0) > 0,
      };
    }
    const stageData = overview?.active_jobs_by_stage;
    if (stageData) {
      totals.genRunning = stageData.by_stage.generation.running;
      totals.genQueued = stageData.by_stage.generation.queued;
      totals.evalRunning = stageData.by_stage.referee_eval.running;
      totals.evalQueued = stageData.by_stage.referee_eval.queued;
      for (const [tid, ts] of Object.entries(stageData.by_target || {})) {
        const slot = map[tid];
        if (!slot) continue;
        slot.runningJobs = ts.running;
        slot.queuedJobs = ts.queued;
        slot.genRunning = ts.generation.running;
        slot.genQueued = ts.generation.queued;
        slot.evalRunning = ts.referee_eval.running;
        slot.evalQueued = ts.referee_eval.queued;
      }
    } else {
      for (const j of overview?.recent_jobs || []) {
        const slot = map[j.target_id];
        const isEval = isRefereeEvalJob(j.kind);
        if (j.status === "RUNNING") {
          if (isEval) totals.evalRunning += 1;
          else totals.genRunning += 1;
          if (slot) {
            slot.runningJobs += 1;
            if (isEval) slot.evalRunning += 1;
            else slot.genRunning += 1;
          }
        } else if (j.status === "QUEUED") {
          if (isEval) totals.evalQueued += 1;
          else totals.genQueued += 1;
          if (slot) {
            slot.queuedJobs += 1;
            if (isEval) slot.evalQueued += 1;
            else slot.genQueued += 1;
          }
        }
      }
    }
    return { targetActivity: map, computeTotals: totals };
  }, [targets, overview?.active_jobs_by_stage, overview?.recent_jobs, memData]);

  if (loading && !overview) {
    return (
      <Panel title="工作台">
        <Empty loading>正在加载七赛道基线与系统协作拓扑…</Empty>
      </Panel>
    );
  }
  if (!overview) {
    return (
      <Panel title="工作台">
        <Empty>未能连接本地仪表盘服务</Empty>
      </Panel>
    );
  }

  const c = overview.counts;
  const m = overview.memory;
  const tiers = overview.storage_tiers;
  const usedMb = tiers ? tiers.total_root_mb : overview.storage_mb;
  const hardGb = Number(tiers?.hard_gb || 20);
  const storagePct = Math.min(100, Math.max(2, Math.round((usedMb / (hardGb * 1024)) * 100)));

  const freeGpus = realGpus.filter((g) => !g.disk_hold && g.status === "FREE").length;
  const partialGpus = realGpus.filter((g) => !g.disk_hold && g.status === "PARTIAL").length;
  const nodeCount = new Set(realGpus.map((g) => g.node || g.host)).size;
  const gpuUtilPct = realGpus.length
    ? Math.round((realGpus.filter((g) => g.status === "BUSY").length / realGpus.length) * 100)
    : 0;

  const progSummary = progData?.summary;
  const progressRows = progData?.targets || [];
  const totalRunning = overview.active_jobs_by_stage?.total.running ?? c.running_jobs;
  const totalQueued = overview.active_jobs_by_stage?.total.queued ?? c.queued_jobs;

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">PROTEIN STUDIO · AUTONOMOUS RESEARCH</div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <h1>自主蛋白质设计工作台</h1>
            <IconButton
              label="查看不可篡改客观裁判与系统架构说明"
              onClick={() => setShowArchTip((v) => !v)}
            >
              <HelpCircle size={16} />
            </IconButton>
          </div>
          <p>
            {targets.length} 个竞赛赛道
            <span className="dot-sep">·</span>
            窗口 {timeWindow} 进展监控 · 官方 ESMFold2 (fp32 + full_msa) 裁判锁定 · Horon+SAG2(JEV)
          </p>
        </div>
        <div className="actions">
          <Button variant="outline" size="sm" onClick={onOpenMemory}>
            <BrainCircuit size={14} />
            <span>Horon 记忆图谱</span>
          </Button>
          <Button variant="outline" size="sm" onClick={onOpenCluster}>
            <Cpu size={14} />
            <span>算力与 RSI</span>
          </Button>
          <Tag color={overview.offline_rsi_triggers?.should_trigger ? "amber" : "green"}>
            RSI: {overview.offline_rsi_triggers?.should_trigger ? "待触发" : overview.offline_rsi_triggers?.reason || "HEALTHY"}
          </Tag>
        </div>
      </div>

      {showArchTip && (
        <div className="objective">
          <ShieldCheck size={17} />
          <p>
            以官方 ESMFold2 (fp32 + full_msa + Type==asym ipSAE_min) 为不可篡改客观裁判，通过主轨 RFD4 Partial Diffusion + ProteinMPNN 与辅轨 PAE 6-位点 CDR 演化双引擎闭环，配合 Horon 可执行守卫与 SAG2-JEV 联想召回持续拉升七赛道 5-seed Floor。
          </p>
          <Tag color="green">裁判已锁定</Tag>
        </div>
      )}

      {/* 7-Track Live Progress Strip (Answers: Are metrics improving recently? Which track stalled?) */}
      <Panel
        title={`七赛道进展条 · 窗口 ${timeWindow}`}
        subtitle={`按唯一序列 5-seed 官方 Floor 追踪窗口增益与平稳状态（噪声带 ±${progData?.noise_band ?? 0.008}，点击任意行进入靶点工作台）`}
        action={
          progSummary && (
            <div className="actions mono" style={{ fontSize: 12 }}>
              <Tag color={progSummary.breakthrough_targets.length > 0 ? "green" : "neutral"}>
                显著提升 {progSummary.breakthrough_targets.length} 赛道
              </Tag>
              {progSummary.stalled_targets.length > 0 && (
                <Tag color="amber">停滞 {progSummary.stalled_targets.length}</Tag>
              )}
              <span className="fw-muted">
                +{progSummary.window_evals} 评 · +{progSummary.new_verified_5seed} 条 5s
              </span>
            </div>
          )
        }
      >
        {progressRows.length === 0 ? (
          <Empty loading={!progData}>正在汇总各赛道近期 5-seed Floor 进展…</Empty>
        ) : (
          <div className="fw-progress-strip" role="list">
            {progressRows.map((row) => {
              const isUp = typeof row.delta === "number" && row.delta > row.noise_band;
              const isClimb = typeof row.delta === "number" && row.delta > 1e-6 && !isUp;
              const stairSeries = (row.window_staircase?.length ? row.window_staircase : row.staircase || []).map(
                (p) => p.floor,
              );
              return (
                <button
                  key={row.target_id}
                  type="button"
                  role="listitem"
                  className="fw-progress-row"
                  onClick={() => onSelectTarget(row.target_id)}
                >
                  <span className="fw-pr-target">
                    <strong>{row.target_id}</strong>
                    <span className="mini-chip">{row.molecule_type}</span>
                  </span>
                  <span className="fw-pr-floor mono">
                    <strong>{fmtScore(row.best_floor_now)}</strong>
                    <small className="fw-muted">
                      {row.ctrl_ipsae_min && row.best_floor_now
                        ? `${(row.best_floor_now / row.ctrl_ipsae_min).toFixed(2)}×`
                        : "—"}
                    </small>
                  </span>
                  <span
                    className={
                      "fw-delta-pill mono" +
                      (isUp ? " is-up" : isClimb ? " is-climb" : " is-flat")
                    }
                  >
                    {isUp || isClimb ? `▲ ${fmtDelta(row.delta)}` : fmtDelta(row.delta)}
                  </span>
                  <span className="fw-pr-spark">
                    {stairSeries.length >= 2 ? (
                      <Sparkline
                        data={stairSeries}
                        label={`${row.target_id} Floor`}
                        height={22}
                        color={isUp ? "var(--success)" : "var(--primary)"}
                        variant="line"
                      />
                    ) : (
                      <span className="mono fw-muted" style={{ fontSize: 11 }}>—</span>
                    )}
                  </span>
                  <span className="fw-pr-time mono">
                    {row.last_improvement_at ? `刷新 ${fmtRelativeAgo(row.last_improvement_at)}` : "暂无 5s 刷新"}
                  </span>
                  <span className="fw-pr-counts mono">
                    +{row.new_verified_5seed} 5s · {row.window_evals} 评
                  </span>
                  <span className="fw-pr-status">
                    <Tag status={row.status} />
                    <ChevronRight size={13} className="fw-muted" />
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </Panel>

      {/* 4 Telemetry KPI Cards (with Window Deltas & Consistent Counters) */}
      <section className="fw-kpi-grid" aria-label="系统核心遥测">
        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>唯一序列与官方评价</span>
            <ShieldCheck size={16} />
          </div>
          <div className="fw-kpi-val mono">
            {c.unique_sequences ?? c.candidates} <small>唯一序列 · {c.l0_keep} L0</small>
          </div>
          <div className="fw-kpi-meta">
            <span>
              {c.predictions} 评
              {progSummary ? ` (+${progSummary.window_evals}/${timeWindow})` : ""}
            </span>
            <span>
              {progSummary ? `+${progSummary.new_verified_5seed} 条 5s` : `${c.active_arms} 活跃臂`}
            </span>
          </div>
        </Panel>

        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>GPU 队列与算力集群</span>
            <Cpu size={16} />
          </div>
          <div className="fw-kpi-val mono">
            {totalRunning}R · {totalQueued}Q
            <small> / 完成 {c.succeeded_jobs}</small>
          </div>
          <div className="fw-kpi-meta">
            <span>
              {realGpus.length
                ? `Compute-Hub ${freeGpus} 空闲 · ${partialGpus} 共享 / ${realGpus.length} 卡`
                : "Compute-Hub 未连接"}
            </span>
            <span>{c.failed_jobs > 0 ? `${c.failed_jobs} 失败` : "零失败"}</span>
          </div>
        </Panel>

        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>四级存储与磁盘熔断</span>
            <Tag color={overview.disk_hold?.active ? "red" : "green"}>
              {overview.disk_hold?.active ? "DISK_HOLD" : "健康 OK"}
            </Tag>
          </div>
          <div className="fw-storage-widget">
            <div className="fw-storage-top">
              <span className="mono" style={{ whiteSpace: "nowrap" }}>
                {usedMb.toFixed(1)} MB
                <small> / {hardGb} GB</small>
              </span>
              <span className="mono fw-muted" style={{ fontSize: 11 }}>
                {storagePct}%
              </span>
            </div>
            <div className="fw-meter" title={`软 GC ${tiers?.soft_gb ?? 10} GB · 硬熔断 ${hardGb} GB`}>
              <i style={{ width: `${storagePct}%` }} />
            </div>
            <div className="fw-kpi-meta mono">
              <span>DB {tiers?.db_mb ?? 0}M</span>
              <span>L0 {tiers?.l0_assets_mb ?? 0}M</span>
              <span>Shared {tiers?.shared_targets_mb ?? 0}M</span>
            </div>
          </div>
        </Panel>

        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>Horon 记忆与可执行守卫</span>
            <Activity size={16} />
          </div>
          <div className="fw-kpi-val mono">
            {m.active} <small>/ {m.total} 概念 · {m.transition_edges} 边</small>
          </div>
          <div className="fw-kpi-meta">
            <span>{m.active_guards} Guard · {m.active_sensors} Sensor</span>
            <span>累计 {m.total_blocks} 拦截 · {m.total_helps} 增益</span>
          </div>
        </Panel>
      </section>

      {/* Restored Signature 3-Column Live Collaboration Topology */}
      <Panel
        className={"topology-panel " + (expanded ? "expanded" : "")}
        title="系统实时协作拓扑"
        subtitle="Pi 主脑 + Horon 守卫 → 七大赛道工作流 → Compute-Hub GPU 计算（生成优化 / 官方裁判）→ 门禁与 L0 沉淀（点击任意节点聚焦或跳转）"
        action={
          <div className="actions">
            <Choice
              label="拓扑范围"
              value={focusedTarget || "all"}
              onChange={(v) => setFocusedTarget(v === "all" ? "" : v)}
              options={[
                { value: "all", label: "全部靶点" },
                ...targets.map((t) => ({ value: t.target_id, label: t.target_id })),
              ]}
            />
            <Segments
              value={topoMode}
              onChange={(v) => setTopoMode(v as "map" | "cards")}
              ariaLabel="总览视图切换"
              items={[
                ["map", "协作拓扑"],
                ["cards", "七赛道卡片"],
              ]}
            />
            <IconButton
              label={expanded ? "退出展开" : "展开拓扑画布"}
              onClick={() => setExpanded((v) => !v)}
            >
              <Expand size={16} />
            </IconButton>
          </div>
        }
      >
        {topoMode === "map" ? (
          <div className="topology-viewport">
            <div
              ref={canvasRef}
              className="topology-canvas"
              style={{
                transform: `scale(${zoom})`,
                transformOrigin: "top left",
                width: `${100 / zoom}%`,
              }}
            >
              <TopologyLinks
                canvas={canvasRef}
                zoom={zoom}
                focusedTarget={focusedTarget || undefined}
                targetActivity={targetActivity}
              />

              {/* Column 1: Control Plane & Cognition */}
              <div className="topology-column control-column">
                <div className="column-label">
                  控制面与认知核心<span>Pi · Horon{engineCount ? ` · ${engineCount} 引擎` : ""}</span>
                </div>

                <div className="topo-col-body">
                  <div className="topology-node-shell is-active">
                    <button type="button" className="topology-agent" onClick={() => setFocusedTarget("")}>
                      <span className="node-icon"><Bot size={18} /></span>
                      <span className="topo-node-copy">
                        <strong>Pi 主脑 &amp; MCP</strong>
                        <small className="mono">
                          {c.active_arms > 0 ? `${c.active_arms} 活跃臂调度中` : "事件驱动待命"}
                        </small>
                      </span>
                      <ChevronRight size={14} className="card-affordance" />
                    </button>
                    <span className={"topo-port out " + (focusedTarget ? "active" : "")} data-port-out="pi" />
                  </div>

                  <div className="topology-node-shell is-active">
                    <button type="button" className="topology-agent" onClick={onOpenMemory}>
                      <span className="node-icon"><BrainCircuit size={18} /></span>
                      <span className="topo-node-copy">
                        <strong>Horon 神经记忆</strong>
                        <small className="mono">
                          {m.active}/{m.total} 概念 · {m.active_guards}G/{m.active_triggers ?? 0}T
                        </small>
                      </span>
                      <ChevronRight size={14} className="card-affordance" />
                    </button>
                    <span
                      className={
                        "topo-port out " +
                        (Object.values(targetActivity).some((a) => a.hasGuard) ? "waiting" : "")
                      }
                      data-port-out="memory"
                    />
                  </div>

                  <div className={"topology-node-shell " + (totalRunning > 0 || totalQueued > 0 ? "is-active" : "")}>
                    <button type="button" className="topology-agent" onClick={onOpenCluster}>
                      <span className="node-icon"><Cpu size={18} /></span>
                      <span className="topo-node-copy">
                        <strong>0-LLM Worker</strong>
                        <small className="mono">
                          {totalRunning}R · {totalQueued}Q 排队
                        </small>
                      </span>
                      <ChevronRight size={14} className="card-affordance" />
                    </button>
                    <span
                      className={"topo-port out " + (totalRunning > 0 ? "active" : totalQueued > 0 ? "waiting" : "")}
                      data-port-out="worker"
                    />
                  </div>

                  <div className={"topology-node-shell " + (c.active_arms > 0 ? "is-active" : "")}>
                    <button type="button" className="topology-agent" onClick={onOpenCluster}>
                      <span className="node-icon"><Sparkles size={18} /></span>
                      <span className="topo-node-copy">
                        <strong>多引擎 E1–E3 RSI</strong>
                        <small className="mono">
                          {c.active_arms} 活跃臂{engineCount ? ` · ${engineCount} 引擎` : ""}
                        </small>
                      </span>
                      <ChevronRight size={14} className="card-affordance" />
                    </button>
                    <span className={"topo-port out " + (c.active_arms > 0 ? "active" : "")} data-port-out="flywheel" />
                  </div>
                </div>
              </div>

              {/* Column 2: 7 Research Target Tracks */}
              <div className="topology-column targets-column">
                <div className="column-label">
                  靶点工作流<span>骨架探索 · CDR 进化 · 官方复核 · L0 留存</span>
                </div>
                <div className="topo-col-body">
                  {targets.map((t: TargetSummary) => {
                    const tid = t.target_id;
                    const act = targetActivity[tid] || { activeArms: 0, runningJobs: 0, queuedJobs: 0 };
                    const isFocused = focusedTarget === tid;
                    const isDimmed = Boolean(focusedTarget && !isFocused);
                    const stateTone = act.runningJobs > 0 ? "running" : act.queuedJobs > 0 ? "waiting" : "idle";
                    const bestVal = t.best_floor ?? t.best_single;
                    const tProg = progByTarget.get(tid);
                    const activeTargetArms = (armsData?.arms || []).filter(
                      (a) => a.target_id === tid && (a.status === "ACTIVE" || a.status === "PAUSED"),
                    );
                    const hasGain = tProg?.delta != null && tProg.delta > (tProg.noise_band || 0.008);

                    return (
                      <div
                        key={tid}
                        data-target-node={tid}
                        className={
                          "target-node " +
                          (act.runningJobs > 0 ? "is-running " : "") +
                          (act.runningJobs === 0 && act.queuedJobs > 0 ? "is-waiting " : "") +
                          (isFocused ? "is-focused " : "is-compact ") +
                          (isDimmed ? "is-dimmed " : "")
                        }
                      >
                        <span className={`topo-port in ${stateTone}`} data-port-in={tid} />
                        <button
                          type="button"
                          className="target-node-title"
                          onClick={() => setFocusedTarget(isFocused ? "" : tid)}
                        >
                          <span className="target-monogram">{tid.slice(0, 2)}</span>
                          <strong className="topo-t-id">{tid}</strong>
                          <span className="mini-chip topo-t-type">{t.molecule_type}</span>
                          <span className="mini-chip accent mono topo-t-score">
                            {bestVal != null ? fmtScore(bestVal, 3) : "—"}
                          </span>
                          <span className={"topo-t-delta mono" + (hasGain ? " is-win" : "")}>
                            {hasGain && tProg?.delta != null ? `+${tProg.delta.toFixed(3)}` : ""}
                          </span>
                          <span className={"fw-ratio mono topo-t-ratio " + ((t.ctrl_ratio ?? 0) >= 1.0 ? "is-win" : "")}>
                            {t.ctrl_ratio != null ? `${t.ctrl_ratio.toFixed(2)}×` : "—"}
                          </span>
                          <small className="topo-t-state mono">
                            {act.runningJobs > 0
                              ? `${act.runningJobs} 运行`
                              : act.queuedJobs > 0
                                ? `${act.queuedJobs} 排队`
                                : `${t.unique_sequences ?? t.candidates} 序`}
                          </small>
                          <ChevronRight size={14} className={"card-affordance " + (isFocused ? "rotated" : "")} />
                        </button>

                        {isFocused && (
                          <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 8 }}>
                            <div className="topo-fw-subline mono">
                              <span>活跃臂 {act.activeArms}</span>
                              <span>唯一序列 {t.unique_sequences ?? t.candidates}</span>
                              <span>3D {t.with_cif ?? 0}</span>
                              {t.calibrated_vram_gb ? <span>VRAM {t.calibrated_vram_gb}G</span> : null}
                            </div>
                            {activeTargetArms.length > 0 && (
                              <div className="topo-fw-subline mono">
                                {activeTargetArms.map((a) => (
                                  <span key={a.arm_id}>
                                    {a.engine_mode} (R{a.round_idx} · UCB {a.priority_ucb.toFixed(1)})
                                  </span>
                                ))}
                              </div>
                            )}
                            <div className="target-focus-links">
                              <Button variant="outline" size="sm" onClick={() => onSelectTarget(tid)}>
                                进入 {tid} 3D 工作台
                                <ArrowUpRight size={13} />
                              </Button>
                              <Button variant="ghost" size="sm" onClick={onOpenMemory}>
                                相关 Horon 记忆
                                <ArrowUpRight size={13} />
                              </Button>
                            </div>
                          </div>
                        )}
                        <span className={`topo-port out ${stateTone}`} data-port-out={tid} />
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Column 3: Unified Compute-Hub Execution (Gen + Referee Eval) & Deterministic Gate / L0 Storage */}
              <div className="topology-column resources-column">
                <div className="column-label">
                  算力执行与结果沉淀<span>GPU · 门禁 · 存储</span>
                </div>
                <div className="topo-col-body">

                <div className={"compute-cluster-card " + (c.running_jobs > 0 || realGpus.length > 0 ? "is-active" : "")}>
                  <button
                    type="button"
                    className="compute-cluster-head"
                    data-resource="gpu"
                    onClick={onOpenCluster}
                  >
                    <div className="resource-node-head">
                      <Cpu size={18} />
                      <strong>Compute-Hub GPU 集群</strong>
                      <ChevronRight size={14} className="card-affordance" />
                    </div>
                    <b className="mono">
                      {freeGpus + partialGpus}
                      <small> 可用 / {realGpus.length} 卡</small>
                    </b>
                    <div className="resource-meter">
                      <i style={{ width: `${Math.max(4, gpuUtilPct)}%` }} />
                    </div>
                    <span className="mono">
                      {realGpus.length ? `${nodeCount} 节点 · ${totalRunning}R / ${totalQueued}Q` : "等待 Compute-Hub 连接"}
                    </span>
                  </button>

                  <div className="compute-stage-divider">
                    <span>承载的两类 GPU 计算</span>
                  </div>

                  <div className="compute-stage-list">
                    <div
                      className={
                        "compute-stage-shell " +
                        (computeTotals.genRunning > 0
                          ? "is-running"
                          : computeTotals.genQueued > 0
                            ? "is-waiting"
                            : "")
                      }
                    >
                      <span
                        className={
                          "topo-port in " +
                          (computeTotals.genRunning > 0
                            ? "active"
                            : computeTotals.genQueued > 0
                              ? "waiting"
                              : "")
                        }
                        data-port-in="compute-gen"
                      />
                      <button
                        type="button"
                        className="compute-stage-row"
                        data-resource="compute-gen"
                        onClick={onOpenCluster}
                      >
                        <div className="compute-stage-top">
                          <Sparkles size={14} />
                          <strong>生成与优化</strong>
                          <span
                            className={
                              "compute-stage-pill mono " +
                              (computeTotals.genRunning > 0
                                ? "is-running"
                                : computeTotals.genQueued > 0
                                  ? "is-waiting"
                                  : "")
                            }
                          >
                            {computeTotals.genRunning > 0 || computeTotals.genQueued > 0
                              ? `${computeTotals.genRunning}R · ${computeTotals.genQueued}Q`
                              : "待命"}
                          </span>
                        </div>
                        <small className="mono">RFD4 微扰 · ProteinMPNN · CDR</small>
                      </button>
                    </div>

                    <div
                      className={
                        "compute-stage-shell " +
                        (computeTotals.evalRunning > 0
                          ? "is-running"
                          : computeTotals.evalQueued > 0
                            ? "is-waiting"
                            : "")
                      }
                    >
                      <span
                        className={
                          "topo-port in " +
                          (computeTotals.evalRunning > 0
                            ? "active"
                            : computeTotals.evalQueued > 0
                              ? "waiting"
                              : "")
                        }
                        data-port-in="compute-eval"
                      />
                      <button
                        type="button"
                        className="compute-stage-row"
                        data-resource="compute-eval"
                        onClick={() => onSelectTarget(focusedTarget || targets[0]?.target_id || "EGFR")}
                      >
                        <div className="compute-stage-top">
                          <ShieldCheck size={14} />
                          <strong>官方裁判评价</strong>
                          <span
                            className={
                              "compute-stage-pill mono " +
                              (computeTotals.evalRunning > 0
                                ? "is-running"
                                : computeTotals.evalQueued > 0
                                  ? "is-waiting"
                                  : "")
                            }
                          >
                            {computeTotals.evalRunning > 0 || computeTotals.evalQueued > 0
                              ? `${computeTotals.evalRunning}R · ${computeTotals.evalQueued}Q`
                              : "待命"}
                          </span>
                        </div>
                        <small className="mono">
                          ESMFold2 (fp32 + full_msa) · {c.predictions} 次锁定
                        </small>
                      </button>
                    </div>
                  </div>
                </div>

                <div className={"topology-node-shell " + (c.l0_keep > 0 ? "is-active" : "")}>
                  <span className={"topo-port in " + (c.l0_keep > 0 ? "active" : "")} data-port-in="storage" />
                  <button type="button" className="resource-node" data-resource="storage" onClick={onOpenCluster}>
                    <div className="resource-node-head">
                      <HardDrive size={18} />
                      <strong>G0–G3 门禁与 L0 存储</strong>
                      <ChevronRight size={14} className="card-affordance" />
                    </div>
                    <b className="mono">
                      {tiers ? tiers.total_root_mb.toFixed(1) : overview.storage_mb}
                      <small> MB / {hardGb}G</small>
                    </b>
                    <div className="resource-meter">
                      <i style={{ width: `${storagePct}%` }} />
                    </div>
                    <span className="mono">
                      L0 留存 {c.l0_keep}/{c.candidates} · 0-GPU ipSAE 复算
                    </span>
                    <span>{overview.disk_hold?.active ? "DISK_HOLD 熔断" : "门禁不可篡改 · 自动四级 GC 保护"}</span>
                  </button>
                </div>
                </div>
              </div>
            </div>

            <div className="canvas-controls">
              <IconButton label="缩小画布" onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.1).toFixed(2))))}>
                <Minus size={14} />
              </IconButton>
              <Button variant="ghost" onClick={() => setZoom(1)}>
                {Math.round(zoom * 100)}%
              </Button>
              <IconButton label="放大画布" onClick={() => setZoom((z) => Math.min(1.25, Number((z + 0.1).toFixed(2))))}>
                <Plus size={14} />
              </IconButton>
              <span>蓝线 = 实时计算链路 · 琥珀虚线 = 排队或 Guard 约束 · 灰线 = L0 沉淀/活跃臂 · 点击任意靶点聚焦</span>
            </div>
          </div>
        ) : (
          <div className="target-grid" style={{ marginBottom: 0 }}>
            {targets.map((t: TargetSummary) => (
              <TargetCard
                key={t.target_id}
                target={t}
                progress={progByTarget.get(t.target_id)}
                onClick={() => onSelectTarget(t.target_id)}
              />
            ))}
          </div>
        )}
      </Panel>

      {/* Recent Key Changes Feed */}
      <Panel
        title={`最近关键变化时间线 · 窗口 ${timeWindow}`}
        subtitle="汇聚 5-seed Floor 刷新、RSI 自适应调整、Horon 审阅与 Director 巡检结论"
      >
        <RecentChangesFeed
          events={changesData?.events || []}
          loading={changesLoading}
          onSelectTarget={onSelectTarget}
          onOpenMemory={onOpenMemory}
          onOpenCluster={onOpenCluster}
        />
      </Panel>

      {/* MAP-Elites Cluster Representatives */}
      <Panel
        title={`MAP-Elites 多样性簇代表 · ${activeEliteTarget}`}
        subtitle="按唯一序列与真实家族聚类去重，优先展示 5-seed 官方 Floor 最优序列，维持多样性父本池质量"
        action={
          <Segments
            value={activeEliteTarget}
            onChange={(v) => {
              setEliteTarget(v);
              setShowAllElites(false);
            }}
            ariaLabel="切换 MAP-Elites 靶点"
            items={targets.map((t) => [t.target_id, t.target_id])}
          />
        }
      >
        {elitesLoading && !elitesData ? (
          <Empty loading>正在加载簇代表序列…</Empty>
        ) : !elitesData?.elites?.length ? (
          <Empty>该靶点暂无已完成打分的簇代表序列</Empty>
        ) : (
          <>
            <div className="fw-elites-grid">
              {(showAllElites ? elitesData.elites : elitesData.elites.slice(0, 9)).map((e) => {
                const isFloor = Boolean(e.is_verified_floor ?? e.n_seeds >= 5);
                const scoreLabel = isFloor ? "5s Floor" : e.n_seeds >= 2 ? `部分(${e.n_seeds}s)` : "1s 初筛";
                const clusterLabel =
                  e.cluster_source === "family_fallback"
                    ? `家族 ${e.cluster_id}（未聚类）`
                    : `簇 ${e.cluster_id}`;
                return (
                  <Panel key={e.cluster_id} className="fw-elite-card">
                    <div className="fw-arm-top">
                      <div className="min-w-0">
                        <strong className="mono fw-arm-id" title={e.candidate_id}>
                          {e.seq_key ? `${activeEliteTarget}·${e.seq_key.slice(0, 6)}` : middleEllipsis(e.candidate_id, 10, 10)}
                        </strong>
                        <div className="fw-subcell mono">
                          {clusterLabel} · {e.cluster_members} 唯一序列 · {e.seq_len} aa
                        </div>
                      </div>
                      <Button
                        variant="ghost"
                        size="sm"
                        style={{ whiteSpace: "nowrap", flexShrink: 0 }}
                        onClick={() => onSelectTarget(activeEliteTarget, e.seq_key || e.candidate_id)}
                      >
                        查看 3D
                      </Button>
                    </div>
                    <div className="fw-arm-metrics mono">
                      <span>
                        {scoreLabel}{" "}
                        <strong className={isFloor ? "" : "fw-muted"}>
                          {fmtScore(e.ipsae_worst ?? e.ipsae_best)}
                        </strong>
                      </span>
                      <span>Mean <strong>{fmtScore(e.ipsae_mean)}</strong></span>
                      <span>Best <strong>{fmtScore(e.ipsae_best)}</strong></span>
                      <span>pLDDT <strong>{fmtScore(e.plddt_mean, 1)}</strong></span>
                    </div>
                    <div className="fw-arm-recipe">
                      <Tag color={isFloor ? "green" : e.n_seeds >= 2 ? "blue" : "amber"}>
                        {isFloor ? "5-seed Floor" : `${e.n_seeds} Seed(s)`}
                      </Tag>
                      {e.has_cif && <Tag color="green">3D CIF</Tag>}
                      {e.has_pae && <Tag color="blue">PAE 矩阵</Tag>}
                      {e.ctrl_ratio != null && (
                        <Tag color={e.ctrl_ratio >= 1.0 ? "green" : "amber"}>{e.ctrl_ratio.toFixed(2)}× Ctrl</Tag>
                      )}
                    </div>
                  </Panel>
                );
              })}
            </div>
            {elitesData.elites.length > 9 && (
              <div style={{ marginTop: 10, textAlign: "center" }}>
                <Button variant="outline" size="sm" onClick={() => setShowAllElites((v) => !v)}>
                  {showAllElites ? "收起至前 9 簇" : `查看全部 ${elitesData.elites.length} 个多样性簇`}
                </Button>
              </div>
            )}
          </>
        )}
      </Panel>

      {/* Recent GPU Jobs */}
      <Panel
        title="飞轮 GPU 队列与执行明细"
        subtitle="0-LLM 后台 Worker（.venv/bin/python -m src.cli worker）自动认领 QUEUED 作业"
      >
        {!overview.recent_jobs?.length ? (
          <Empty>当前暂无 GPU 作业记录</Empty>
        ) : (
          <div className="fw-table-wrap">
            <table className="fw-table">
              <thead>
                <tr>
                  <th>作业 ID</th>
                  <th>靶点 / 研究臂</th>
                  <th>阶段类型</th>
                  <th>节点卡位</th>
                  <th>申请 / 峰值显存</th>
                  <th>进度</th>
                  <th>状态</th>
                  <th>时间</th>
                </tr>
              </thead>
              <tbody>
                {overview.recent_jobs.slice(0, 15).map((j) => {
                  const hasErr = Boolean(j.error_summary);
                  const open = expandedJob === j.job_id;
                  return (
                    <Fragment key={j.job_id}>
                      <tr key={j.job_id}>
                        <td className="mono">{j.job_id}</td>
                        <td>
                          <strong>{j.target_id}</strong>
                          <div className="fw-subcell mono">{j.arm_id}</div>
                        </td>
                        <td>{shortJobKind(j.kind)}</td>
                        <td className="mono">{j.host ? `${j.host}:${j.gpu_index ?? "-"}` : "队列等待"}</td>
                        <td className="mono">
                          {j.requested_vram_gb}G / {j.observed_peak_mb ? `${(j.observed_peak_mb / 1024).toFixed(1)}G` : "—"}
                        </td>
                        <td className="mono">{j.n_preds_done} / {j.n_preds_planned}</td>
                        <td>
                          <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                            <Tag color={tone(j.status)}>{j.status}</Tag>
                            {hasErr && (
                              <button
                                type="button"
                                className="fw-err-toggle"
                                aria-expanded={open}
                                aria-label="展开或收起错误详情"
                                onClick={() => setExpandedJob(open ? null : j.job_id)}
                              >
                                <ChevronDown
                                  size={13}
                                  style={{ transform: open ? "rotate(180deg)" : "none", transition: "transform 150ms" }}
                                />
                              </button>
                            )}
                          </div>
                        </td>
                        <td className="mono">{fmtTime(j.finished_at || j.started_at)}</td>
                      </tr>
                      {open && j.error_summary && (
                        <tr className="fw-err-row">
                          <td colSpan={8}>
                            <code>{j.error_summary}</code>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  );
}

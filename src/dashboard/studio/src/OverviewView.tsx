import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  Bot,
  BrainCircuit,
  ChevronRight,
  Cpu,
  Expand,
  HardDrive,
  Minus,
  Plus,
  ShieldCheck,
  Sparkles,
  Target,
} from "lucide-react";
import { Button, Choice, Empty, IconButton, Panel, Segments, Tag } from "./ui";
import {
  useApiResource,
  type ClusterSnapshot,
  type EliteRow,
  type FlywheelArm,
  type FlywheelOverview,
  type MemoryOverview,
  type TargetSummary,
} from "./api";
import { fmtScore, fmtTime, shortJobKind, tone } from "./domain";
import { TopologyLinks, type TargetActivity } from "./TopologyLinks";

function isRefereeEvalJob(kind?: string | null): boolean {
  const k = String(kind || "").toUpperCase();
  return k.includes("ESMFOLD") || k.includes("STABILITY") || k.includes("SCORE") || k.includes("EVAL");
}

export function OverviewView({
  overview,
  loading,
  epoch,
  onSelectTarget,
  onOpenMemory,
  onOpenCluster,
}: {
  overview: FlywheelOverview | null;
  loading: boolean;
  epoch: number;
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
    return { targetActivity: map, computeTotals: totals };
  }, [targets, overview?.recent_jobs, memData]);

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
  const totalGb = Number(overview.disk_hold?.disk_used_gb ?? ((tiers?.total_root_mb || 0) / 1024));
  const hardGb = Number(tiers?.hard_gb || 20);
  const storagePct = Math.min(100, Math.max(2, Math.round((totalGb / hardGb) * 100)));

  const freeGpus = realGpus.filter((g) => !g.disk_hold && g.status === "FREE").length;
  const partialGpus = realGpus.filter((g) => !g.disk_hold && g.status === "PARTIAL").length;
  const nodeCount = new Set(realGpus.map((g) => g.node || g.host)).size;
  const gpuUtilPct = realGpus.length
    ? Math.round((realGpus.filter((g) => g.status === "BUSY").length / realGpus.length) * 100)
    : 0;

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">PROTEIN STUDIO · AUTONOMOUS RESEARCH</div>
          <h1>自主蛋白质设计工作台</h1>
          <p>
            {targets.length} 个竞赛赛道
            <span className="dot-sep">·</span>
            Pi 原生 MCP 驱动 · 双引擎闭环 · Horon+SAG2(JEV) 记忆 · 可验证 L3a/L3b RSI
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

      <div className="objective">
        <Target size={18} />
        <p>
          以官方 ESMFold2 (fp32 + full_msa + Type==asym ipSAE_min) 为不可篡改客观裁判，通过主轨 RFD4 Partial Diffusion + ProteinMPNN 与辅轨 PAE 6-位点 CDR 演化双引擎闭环，配合 Horon 可执行守卫与 SAG2-JEV 联想召回持续拉升七赛道 Floor。
        </p>
        <div className="actions">
          <Tag color="green">裁判已锁定</Tag>
        </div>
      </div>

      {/* 4 Telemetry KPI Cards */}
      <section className="fw-kpi-grid" aria-label="系统核心遥测">
        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>L0 资产与官方评价</span>
            <ShieldCheck size={16} />
          </div>
          <div className="fw-kpi-val mono">
            {c.l0_keep} <small>/ {c.candidates} 种子候选</small>
          </div>
          <div className="fw-kpi-meta">
            <span>{c.predictions} 次 ESMFold2 评价</span>
            <span>{c.active_arms} 个活跃研究臂</span>
          </div>
        </Panel>

        <Panel className="fw-kpi-card">
          <div className="fw-kpi-head">
            <span>GPU 队列与算力集群</span>
            <Cpu size={16} />
          </div>
          <div className="fw-kpi-val mono">
            {c.running_jobs}R · {c.queued_jobs}Q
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
            <HardDrive size={16} />
          </div>
          <div className="fw-storage-widget">
            <div className="fw-storage-top">
              <span className="mono" style={{ whiteSpace: "nowrap" }}>
                {tiers ? `${tiers.total_root_mb.toFixed(1)} MB` : `${overview.storage_mb} MB`}
                <small> / {hardGb}G</small>
              </span>
              <Tag color={overview.disk_hold?.active ? "red" : "green"}>
                {overview.disk_hold?.active ? "DISK_HOLD" : "存储健康 OK"}
              </Tag>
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
            {m.active} <small>概念 · {m.transition_edges} 联想边</small>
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
              <div className="topology-column">
                <div className="column-label">
                  控制面与认知核心<span>Pi 内核 · Horon · 6 引擎</span>
                </div>

                <div className="topology-node-shell is-active">
                  <button type="button" className="topology-agent" onClick={() => setFocusedTarget("")}>
                    <span className="node-icon"><Bot size={18} /></span>
                    <span className="topo-node-copy">
                      <strong>Pi 主脑 &amp; MCP</strong>
                      <small className="mono">13 Tools · 5 Skills</small>
                    </span>
                    <i className="enabled-dot" />
                    <ChevronRight size={14} className="card-affordance" />
                  </button>
                  <span className="topo-port out active" data-port-out="pi" />
                </div>

                <div className="topology-node-shell is-active">
                  <button type="button" className="topology-agent" onClick={onOpenMemory}>
                    <span className="node-icon"><BrainCircuit size={18} /></span>
                    <span className="topo-node-copy">
                      <strong>Horon 神经记忆</strong>
                      <small className="mono">
                        {m.active} 概念 · {m.active_guards}G/{m.active_triggers ?? 0}T
                      </small>
                    </span>
                    <i className="enabled-dot" />
                    <ChevronRight size={14} className="card-affordance" />
                  </button>
                  <span className="topo-port out active" data-port-out="memory" />
                </div>

                <div className={"topology-node-shell " + (c.running_jobs > 0 || c.queued_jobs > 0 ? "is-active" : "")}>
                  <button type="button" className="topology-agent" onClick={onOpenCluster}>
                    <span className="node-icon"><Cpu size={18} /></span>
                    <span className="topo-node-copy">
                      <strong>0-LLM 飞轮 Worker</strong>
                      <small className="mono">
                        {c.running_jobs}R · {c.queued_jobs}Q 排队
                      </small>
                    </span>
                    <i className={c.running_jobs > 0 ? "pulse-dot" : c.queued_jobs > 0 ? "enabled-dot" : "quiet-dot"} />
                    <ChevronRight size={14} className="card-affordance" />
                  </button>
                  <span
                    className={"topo-port out " + (c.running_jobs > 0 ? "active" : c.queued_jobs > 0 ? "waiting" : "")}
                    data-port-out="worker"
                  />
                </div>

                <div className={"topology-node-shell " + (c.active_arms > 0 ? "is-active" : "")}>
                  <button type="button" className="topology-agent" onClick={onOpenCluster}>
                    <span className="node-icon"><Sparkles size={18} /></span>
                    <span className="topo-node-copy">
                      <strong>多引擎与 E1–E3 RSI</strong>
                      <small className="mono">{c.active_arms} 活跃臂 · 6 引擎</small>
                    </span>
                    <i className={c.active_arms > 0 ? "enabled-dot" : "quiet-dot"} />
                    <ChevronRight size={14} className="card-affordance" />
                  </button>
                  <span className={"topo-port out " + (c.active_arms > 0 ? "active" : "")} data-port-out="flywheel" />
                </div>
              </div>

              {/* Column 2: 7 Research Target Tracks */}
              <div className="topology-column targets-column">
                <div className="column-label">
                  靶点工作流<span>骨架探索 · CDR 进化 · 官方复核 · L0 留存</span>
                </div>
                {targets.map((t: TargetSummary) => {
                  const tid = t.target_id;
                  const act = targetActivity[tid] || { activeArms: 0, runningJobs: 0, queuedJobs: 0 };
                  const isFocused = focusedTarget === tid;
                  const isDimmed = Boolean(focusedTarget && !isFocused);
                  const stateTone = act.runningJobs > 0 ? "running" : act.queuedJobs > 0 ? "waiting" : "idle";
                  const bestVal = t.best_floor ?? t.best_single;
                  const targetArms = (armsData?.arms || []).filter((a) => a.target_id === tid);

                  return (
                    <div
                      key={tid}
                      data-target-node={tid}
                      className={
                        "target-node " +
                        (act.runningJobs > 0 ? "is-running " : "") +
                        (act.runningJobs === 0 && act.queuedJobs > 0 ? "is-waiting " : "") +
                        (isFocused ? "is-focused " : "") +
                        (isDimmed ? "is-compact" : "")
                      }
                    >
                      <span className={`topo-port in ${stateTone}`} data-port-in={tid} />
                      <button
                        type="button"
                        className="target-node-title"
                        onClick={() => setFocusedTarget(isFocused ? "" : tid)}
                      >
                        <span className="target-monogram">{tid.slice(0, 2)}</span>
                        <strong>{tid}</strong>
                        <span className="topo-score-badges mono">
                          <span className="mini-chip">{t.molecule_type}</span>
                          {bestVal != null && <span className="mini-chip accent">{fmtScore(bestVal, 3)}</span>}
                          {t.ctrl_ratio != null && (
                            <span className={"fw-ratio " + (t.ctrl_ratio >= 1.0 ? "is-win" : "")}>
                              {t.ctrl_ratio.toFixed(2)}×
                            </span>
                          )}
                        </span>
                        <small>
                          {act.runningJobs > 0
                            ? `${act.runningJobs} 运行`
                            : act.queuedJobs > 0
                              ? `${act.queuedJobs} 排队`
                              : `${t.with_cif ?? 0} 3D`}
                        </small>
                        <ChevronRight size={14} className={"card-affordance " + (isFocused ? "rotated" : "")} />
                      </button>

                      {!isDimmed && (
                        <div className="topo-fw-subline mono">
                          <span>活跃臂 {act.activeArms}</span>
                          <span>候选 {t.candidates}</span>
                          <span>3D {t.with_cif ?? 0}</span>
                          {t.calibrated_vram_gb ? <span>VRAM {t.calibrated_vram_gb}G</span> : null}
                        </div>
                      )}

                      {isFocused && (
                        <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 8 }}>
                          {targetArms.length > 0 && (
                            <div className="topo-fw-subline mono">
                              {targetArms.map((a) => (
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

              {/* Column 3: Unified Compute-Hub Execution (Gen + Referee Eval) & Deterministic Gate / L0 Storage */}
              <div className="topology-column resources-column">
                <div className="column-label">算力执行与结果沉淀</div>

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
                      {realGpus.length ? `${nodeCount} 节点 · ${c.running_jobs}R / ${c.queued_jobs}Q` : "等待 Compute-Hub 连接"}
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
          <div className="target-overview" style={{ marginBottom: 0 }}>
            {targets.map((t: TargetSummary) => {
              const act = targetActivity[t.target_id];
              const running = (act?.runningJobs || 0) > 0;
              const scoreVal = t.best_floor ?? t.best_single;
              const cCount = t.candidates ?? 0;
              const l0Count = t.l0_count ?? t.with_cif ?? 0;
              return (
                <Button
                  key={t.target_id}
                  variant="ghost"
                  className="target-card"
                  onClick={() => onSelectTarget(t.target_id)}
                >
                  <div className="target-card-top">
                    <span className="target-monogram">{t.target_id.slice(0, 2)}</span>
                    <strong>{t.target_id}</strong>
                    <span className="mini-chip">{t.molecule_type}</span>
                    <i className={running ? "pulse-dot" : t.active_arms > 0 ? "enabled-dot" : "quiet-dot"} />
                  </div>
                  <div className="target-card-score mono">
                    {fmtScore(scoreVal)}
                    <span>{t.best_floor != null ? "官方 Floor" : "官方 Single"}</span>
                    {t.ctrl_ratio != null && (
                      <small className={"target-card-ref " + (t.ctrl_ratio >= 1.0 ? "is-win" : "")}>
                        {t.ctrl_ratio.toFixed(2)}× Ctrl ({fmtScore(t.ctrl_ipsae_min, 3)})
                      </small>
                    )}
                  </div>
                  <div className="target-card-counts">
                    <span><b>{cCount}</b>候选</span>
                    <span><b>{t.with_cif ?? 0}</b>3D</span>
                    <span><b>{t.active_arms}</b>活跃臂</span>
                  </div>
                  <div className="micro-funnel" aria-hidden="true">
                    <i style={{ width: (cCount ? (l0Count / cCount) * 100 : 0) + "%" }} />
                    <i style={{ width: (scoreVal ? Math.min(100, scoreVal * 100) : 0) + "%" }} />
                  </div>
                  <small className="mono">
                    {running
                      ? "GPU 作业运行中"
                      : `校准显存 ${t.calibrated_vram_gb ?? "—"}G · ${t.len_min ?? 40}-${t.len_max ?? 150}aa`}
                  </small>
                </Button>
              );
            })}
          </div>
        )}
      </Panel>

      {/* MAP-Elites Cluster Champions */}
      <Panel
        title={`MAP-Elites 多样性簇冠军 · ${activeEliteTarget}`}
        subtitle="每个序列聚类仅保留官方分最高代表，确保 Top-20 导出多样性与双轨精修父本池质量"
        action={
          <Segments
            value={activeEliteTarget}
            onChange={setEliteTarget}
            ariaLabel="切换 MAP-Elites 靶点"
            items={targets.map((t) => [t.target_id, t.target_id])}
          />
        }
      >
        {elitesLoading && !elitesData ? (
          <Empty loading>正在加载簇冠军…</Empty>
        ) : !elitesData?.elites?.length ? (
          <Empty>该靶点暂无已完成打分的簇冠军</Empty>
        ) : (
          <div className="fw-arms-grid">
            {elitesData.elites.slice(0, 9).map((e) => (
              <Panel key={e.cluster_id} className="fw-arm-card">
                <div className="fw-arm-top">
                  <div className="min-w-0">
                    <strong className="mono fw-arm-id">{e.candidate_id}</strong>
                    <div className="fw-subcell mono">
                      簇 {e.cluster_id} · {e.cluster_members} 成员 · {e.seq_len} aa
                    </div>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    style={{ whiteSpace: "nowrap", flexShrink: 0 }}
                    onClick={() => onSelectTarget(activeEliteTarget, e.candidate_id)}
                  >
                    查看 3D
                  </Button>
                </div>
                <div className="fw-arm-metrics mono">
                  <span>Floor <strong>{fmtScore(e.ipsae_worst ?? e.ipsae_best)}</strong></span>
                  <span>Mean <strong>{fmtScore(e.ipsae_mean)}</strong></span>
                  <span>Best <strong>{fmtScore(e.ipsae_best)}</strong></span>
                  <span>pLDDT <strong>{fmtScore(e.plddt_mean, 1)}</strong></span>
                </div>
                <div className="fw-arm-recipe">
                  {e.has_cif && <Tag color="green">3D CIF</Tag>}
                  {e.has_pae && <Tag color="blue">PAE 矩阵</Tag>}
                  <Tag color="neutral">{e.n_seeds} Seed(s)</Tag>
                  {e.ctrl_ratio != null && (
                    <Tag color={e.ctrl_ratio >= 1.0 ? "green" : "amber"}>{e.ctrl_ratio.toFixed(2)}× Ctrl</Tag>
                  )}
                </div>
              </Panel>
            ))}
          </div>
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
                      <tr
                        className={hasErr ? "fw-row-clickable" : ""}
                        onClick={() => hasErr && setExpandedJob(open ? null : j.job_id)}
                      >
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
                        <td><Tag color={tone(j.status)}>{j.status}</Tag></td>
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

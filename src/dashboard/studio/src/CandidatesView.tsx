import { useEffect, useMemo, useState } from "react";
import { Check, ChevronDown, ChevronLeft, ChevronRight, Copy, GitBranch, Layers, ShieldCheck } from "lucide-react";
import { Button, Disclosure, Empty, IconButton, Panel, SearchField, Segments, Stat, Tag, useToast } from "./ui";
import {
  useApiResource,
  type FlywheelArm,
  type ProgressPayload,
  type SequenceDetail,
  type SequenceRow,
  type SequencesResponse,
  type TargetSummary,
  type TimeWindow,
} from "./api";
import { fmtDelta, fmtRelativeAgo, fmtScore, fmtTime, middleEllipsis, tone } from "./domain";
import { MolstarViewer } from "./MolstarViewer";
import { TargetCard } from "./components/TargetCard";
import { TargetProgressChart } from "./components/TargetProgressChart";

const DIAG_COLOR: Record<string, string> = {
  NO_CONTACT: "amber",
  CLASH_LOW_CONF: "red",
  UNFOLDED_DOMAIN: "red",
  INTERFACE_SLIP: "amber",
  SEED_SPIKE: "amber",
};

function parseMutatedPositions(mutations: string[]): Set<number> {
  const out = new Set<number>();
  for (const m of mutations || []) {
    const match = m.match(/^[A-Z](\d+)[A-Z]$/);
    if (match) out.add(Number(match[1]));
  }
  return out;
}

function shortEngineLabel(mode?: string | null): string {
  const m = String(mode || "").toUpperCase();
  if (m === "POINT_POLISH") return "PointPolish";
  if (m === "PARTIAL_DIFFUSION") return "PartialDiff";
  if (m === "BREADTH_DE_NOVO") return "DeNovo";
  if (m === "LOCAL_CDR_EVOLVE") return "LocalCDR";
  if (m === "BINDCRAFT2") return "BindCraft2";
  if (m === "PPIFLOW") return "PPIFlow";
  return mode || "—";
}

function displaySeqTitle(s: SequenceRow, compactInFamily = false): string {
  if (s.mutations?.length) {
    const mStr = s.mutations.slice(0, 2).join(", ");
    const more = s.mutations.length > 2 ? ` +${s.mutations.length - 2}` : "";
    if (compactInFamily) return `${mStr}${more}`;
    const prefix = s.cluster_id || s.target_id;
    return `${prefix} · ${mStr}${more}`;
  }
  if (compactInFamily) {
    const seedMatch = s.rep_candidate_id.match(/(seed-\d+|b\d+-s\d+)$/i);
    return seedMatch ? seedMatch[1] : `变体 ${s.seq_key.slice(0, 6)}`;
  }
  return `${s.cluster_id || s.target_id} · ${s.seq_key.slice(0, 6)}`;
}

function tierBadgeMeta(evalTier: SequenceRow["eval_tier"], nSeeds: number): { label: string; shortLabel: string; color: string; isFloor: boolean } {
  if (evalTier === "FLOOR_5S") return { label: "5-seed Floor", shortLabel: "5s", color: "green", isFloor: true };
  if (evalTier === "PARTIAL") return { label: `部分复评 ${nSeeds}/5`, shortLabel: `${nSeeds}/5`, color: "blue", isFloor: false };
  if (evalTier === "SINGLE") return { label: "1-seed 初筛", shortLabel: "1s", color: "amber", isFloor: false };
  if (evalTier === "AUDIT") return { label: "T0 拦截", shortLabel: "拦截", color: "red", isFloor: false };
  return { label: "待测", shortLabel: "待测", color: "neutral", isFloor: false };
}

export function CandidatesView({
  targets,
  selectedTarget,
  onChangeTarget,
  initialCandidateId,
  onSelectSequenceKey,
  timeWindow = "24h",
  dark,
  epoch,
}: {
  targets: TargetSummary[];
  selectedTarget: string;
  onChangeTarget: (t: string) => void;
  initialCandidateId?: string;
  onSelectSequenceKey?: (seqKey: string) => void;
  timeWindow?: TimeWindow;
  dark: boolean;
  epoch: number;
}) {
  const toast = useToast();
  const [query, setQuery] = useState("");
  const [tierView, setTierView] = useState<"verified" | "single" | "unscored" | "audit">("verified");
  const [assetFilter, setAssetFilter] = useState<"all" | "cif" | "pae">("all");
  const [groupByFamily, setGroupByFamily] = useState(true);
  const [familyOpenState, setFamilyOpenState] = useState<Record<string, boolean>>({});
  const [selection, setSelection] = useState<{ target: string; key: string }>(() => ({
    target: selectedTarget,
    key: initialCandidateId || "",
  }));
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (initialCandidateId) {
      setSelection({ target: selectedTarget, key: initialCandidateId });
    } else if (selection.target !== selectedTarget) {
      setSelection({ target: selectedTarget, key: "" });
      setFamilyOpenState({});
    }
  }, [initialCandidateId, selectedTarget, selection.target]);

  const selectedKey = selection.target === selectedTarget ? selection.key : initialCandidateId || "";

  const { data: armsData } = useApiResource<{ arms: FlywheelArm[] }>("/api/flywheel/arms", 15000, epoch);
  const { data: allProgData } = useApiResource<ProgressPayload>(
    `/api/flywheel/progress?window=${timeWindow}`,
    20000,
    epoch,
  );
  const { data: targetProgData } = useApiResource<ProgressPayload>(
    `/api/flywheel/progress?window=${timeWindow}&target=${encodeURIComponent(selectedTarget)}`,
    20000,
    epoch,
  );
  const { data: seqsData, loading: seqsLoading } = useApiResource<SequencesResponse>(
    `/api/flywheel/sequences?target=${encodeURIComponent(selectedTarget)}&view=${tierView}&sort=tiered&limit=200`,
    15000,
    epoch,
  );

  // If the current target has 0 verified 5-seed sequences, gracefully switch default tab to single
  useEffect(() => {
    if (!seqsData?.counts) return;
    if (tierView === "verified" && seqsData.counts.verified === 0 && seqsData.counts.single > 0) {
      setTierView("single");
    }
  }, [selectedTarget, seqsData?.counts, tierView]);

  const progByTarget = useMemo(() => {
    const m = new Map<string, ProgressPayload["targets"][number]>();
    for (const row of allProgData?.targets || []) m.set(row.target_id, row);
    return m;
  }, [allProgData]);

  const targetProgress = targetProgData?.targets?.[0] || progByTarget.get(selectedTarget) || null;

  const activeTargetMeta = useMemo(
    () => targets.find((t) => t.target_id === selectedTarget) || null,
    [targets, selectedTarget],
  );

  const targetArms = useMemo(
    () => (armsData?.arms || []).filter((a) => a.target_id === selectedTarget),
    [armsData, selectedTarget],
  );
  const activeArms = useMemo(
    () => targetArms.filter((a) => a.status === "ACTIVE" || a.status === "PAUSED"),
    [targetArms],
  );
  const historicalArms = useMemo(
    () => targetArms.filter((a) => a.status !== "ACTIVE" && a.status !== "PAUSED"),
    [targetArms],
  );

  const allSeqs = seqsData?.sequences || [];
  const filteredSeqs = useMemo(() => {
    const q = query.trim().toLowerCase();
    return allSeqs.filter((s) => {
      if (assetFilter === "cif" && !s.has_cif) return false;
      if (assetFilter === "pae" && !s.has_pae) return false;
      if (!q) return true;
      return (
        s.seq_key.toLowerCase().includes(q) ||
        s.rep_candidate_id.toLowerCase().includes(q) ||
        (s.cluster_id || "").toLowerCase().includes(q) ||
        s.arm_id.toLowerCase().includes(q) ||
        s.mutations.some((m) => m.toLowerCase().includes(q)) ||
        s.sequence.toLowerCase().includes(q)
      );
    });
  }, [allSeqs, query, assetFilter]);

  // Only initialize selectedKey when empty and seqsData matches selectedTarget; NEVER hijack explicit deep-link (fixes P0-7)
  useEffect(() => {
    if (!filteredSeqs.length || seqsData?.target_id !== selectedTarget) return;
    if (!selectedKey) {
      const first = filteredSeqs.find((s) => s.has_cif) || filteredSeqs[0];
      setSelection({ target: selectedTarget, key: first.seq_key });
    }
  }, [filteredSeqs, selectedKey, selectedTarget, seqsData?.target_id]);

  // Reset selection when switching targets unless an explicit initialCandidateId was provided
  const handleTargetSwitch = (tid: string) => {
    setSelection({ target: tid, key: "" });
    setFamilyOpenState({});
    onChangeTarget(tid);
  };

  const pickSequence = (key: string) => {
    setSelection({ target: selectedTarget, key });
    onSelectSequenceKey?.(key);
  };

  const { data: detail, loading: detailLoading } = useApiResource<SequenceDetail>(
    selectedKey
      ? `/api/flywheel/sequence?key=${encodeURIComponent(selectedKey)}&target=${encodeURIComponent(selectedTarget)}`
      : null,
    0,
    epoch,
  );

  const activeIdx = filteredSeqs.findIndex(
    (s) => s.seq_key === selectedKey || s.rep_candidate_id === selectedKey || s.seq_key === detail?.seq_key,
  );
  const selectedOutsideList = Boolean(selectedKey && detail && activeIdx < 0);

  // Optional family grouping for the left rail
  const familyGroups = useMemo(() => {
    if (!groupByFamily) return null;
    const map = new Map<string, SequenceRow[]>();
    for (const s of filteredSeqs) {
      const fk = s.cluster_id || s.family_root || s.seq_key;
      const arr = map.get(fk) || [];
      arr.push(s);
      map.set(fk, arr);
    }
    return [...map.entries()].map(([familyKey, members]) => ({
      familyKey,
      members,
      leader: members[0],
    }));
  }, [filteredSeqs, groupByFamily]);

  const toggleFamily = (fk: string, currentlyOpen: boolean) => {
    setFamilyOpenState((prev) => ({ ...prev, [fk]: !currentlyOpen }));
  };

  const activeCand = detail?.candidate || null;
  const activeSeqLen =
    activeCand?.seq_len ?? activeCand?.sequence?.length ?? 0;
  const activeTier = detail ? tierBadgeMeta(detail.eval_tier, detail.n_seeds) : null;
  const mutatedPosSet = useMemo(() => parseMutatedPositions(detail?.mutations || []), [detail?.mutations]);

  const copySequence = async (seq: string) => {
    try {
      await navigator.clipboard.writeText(seq);
      setCopied(true);
      toast("序列已复制");
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      toast("复制失败", true);
    }
  };

  const counts = seqsData?.counts || { verified: 0, single: 0, unscored: 0, audit: 0, total_unique: 0 };
  const armLeaderboard = targetProgress?.arm_leaderboard || [];

  const renderSeqCard = (s: SequenceRow, nested = false) => {
    const isSel = s.seq_key === selectedKey || s.rep_candidate_id === selectedKey || s.seq_key === detail?.seq_key;
    const badge = tierBadgeMeta(s.eval_tier, s.n_seeds);
    const displayVal = s.floor ?? s.partial_worst ?? s.single_best;
    const titleText = displaySeqTitle(s, nested);
    const showCompactTier = tierView !== "verified" || !badge.isFloor;
    return (
      <button
        key={s.seq_key}
        type="button"
        title={`${displaySeqTitle(s, false)} · ${s.rep_candidate_id}`}
        className={
          "rail-item" +
          (isSel ? " active" : "") +
          (nested ? " is-nested" : "") +
          (!badge.isFloor && s.n_seeds > 0 ? " is-unverified" : "")
        }
        onClick={() => pickSequence(s.seq_key)}
      >
        <div className="rail-card-row1">
          <span className="rail-card-title-wrap">
            <strong className="rail-card-title">{titleText}</strong>
            {s.alias_count > 1 && (
              <span
                className="rail-alias-pill mono"
                title={`含 ${s.alias_count} 个生成别名（通过 ${s.t0_pass_alias_count} / 拦截 ${s.rejected_alias_count}）`}
              >
                ×{s.alias_count}
              </span>
            )}
          </span>
          <b className={"rail-card-score mono" + (badge.isFloor ? " is-floor" : " is-single")}>
            {fmtScore(displayVal)}
          </b>
        </div>
        <div className="rail-card-row2 mono">
          <span className="rail-card-meta">
            {shortEngineLabel(s.engine_mode)} · {s.seq_len} aa{!s.has_cif ? " · 无 3D" : ""}
          </span>
          <span className="rail-card-badges">
            {s.g3_status === "PASS" && <span className="rail-g3-chip is-pass">G3</span>}
            {s.g3_status === "CLASH" && <span className="rail-g3-chip is-clash">G3 碰撞</span>}
            {showCompactTier && (
              <span className={`rail-tier-chip tone-${badge.color}`}>{badge.shortLabel}</span>
            )}
          </span>
        </div>
      </button>
    );
  };

  return (
    <div className="fw-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">TARGET EXPLORATION · SEQUENCE-CENTRIC WORKBENCH</div>
          <h1>研究靶点 · {selectedTarget}</h1>
          <p>
            按唯一序列去重聚合跨别名官方多种子复评，严格区分 5-seed Floor 与单种子初筛，保留全部谱系与审计留痕
          </p>
        </div>
        <div className="actions">
          {activeTargetMeta && (
            <>
              <Tag color="blue">{activeTargetMeta.molecule_type}</Tag>
              <Tag color="neutral">
                长度 {activeTargetMeta.len_min ?? 40}–{activeTargetMeta.len_max ?? 150} aa
              </Tag>
              <Tag color="green">校准显存 {activeTargetMeta.calibrated_vram_gb ?? "—"} GB</Tag>
            </>
          )}
        </div>
      </div>

      {/* 7-Target Selector Grid (shared TargetCard with live Δ & status) */}
      <div className="target-grid">
        {targets.map((t) => (
          <TargetCard
            key={t.target_id}
            target={t}
            progress={progByTarget.get(t.target_id)}
            active={t.target_id === selectedTarget}
            onClick={() => handleTargetSwitch(t.target_id)}
          />
        ))}
      </div>

      {/* 5-Seed Floor Staircase + Scatter Progress Chart */}
      <Panel
        title={`${selectedTarget} · 5-Seed Floor 演进曲线与评测分布`}
        subtitle="绿线仅连接 5-seed 官方复核完成的唯一序列；点击任意数据点可直接在下方 3D 工作台定位该序列"
      >
        <TargetProgressChart
          progress={targetProgress}
          onPickSequence={(sk) => pickSequence(sk)}
        />
      </Panel>

      {/* Active/Paused Arms Upfront + Historical Arms Collapsed into Compact Efficiency Table */}
      <div className="fw-arms-section">
        <div className="section-heading">
          <div>
            <h2>
              活跃研究臂{" "}
              <span className="light-label">
                {activeArms.length} 活跃 / 暂停 · {historicalArms.length} 历史已收敛
              </span>
            </h2>
          </div>
        </div>

        {activeArms.length === 0 ? (
          <div className="fw-arms-empty-bar">
            当前靶点无运行中的活跃研究臂（共 {historicalArms.length} 条历史臂已收拢于下方效率排行表）
          </div>
        ) : (
          <div className="fw-arms-grid">
            {activeArms.map((a) => (
              <Panel key={a.arm_id} className="fw-arm-card">
                <div className="fw-arm-top">
                  <strong className="mono">{a.arm_id}</strong>
                  <Tag status={a.status} />
                </div>
                <div className="fw-arm-meta">
                  <Tag color="blue">{a.engine_mode}</Tag>
                  <span className="mono">
                    轮次 R{a.round_idx} · UCB {a.priority_ucb.toFixed(2)} · {a.gpu_hours_spent.toFixed(2)} GPU·h
                  </span>
                </div>
                <div className="fw-arm-scores mono">
                  <span>Floor {fmtScore(a.best_floor_score)}</span>
                  <span>单 seed {fmtScore(a.best_single_score)}</span>
                  <span>表位 {a.epitope_id}</span>
                </div>
              </Panel>
            ))}
          </div>
        )}

        {(historicalArms.length > 0 || armLeaderboard.length > 0) && (
          <Disclosure
            title={`历史研究臂与效率排行 (${historicalArms.length} 已收敛 · 共 ${targetArms.length} 臂)`}
            defaultOpen={false}
          >
            <div className="fw-table-wrap">
              <table className="fw-table">
                <thead>
                  <tr>
                    <th>研究臂 ID</th>
                    <th>引擎</th>
                    <th>状态</th>
                    <th>轮次</th>
                    <th>5s Floor</th>
                    <th>窗口 ΔFloor</th>
                    <th>最近刷新</th>
                    <th>GPU·h</th>
                    <th>Floor 增益 / GPU·h</th>
                  </tr>
                </thead>
                <tbody>
                  {(armLeaderboard.length ? armLeaderboard : targetArms.map((a) => ({
                    arm_id: a.arm_id,
                    engine_mode: a.engine_mode,
                    status: a.status,
                    round_idx: a.round_idx,
                    best_floor: a.best_floor_score,
                    best_single: a.best_single_score,
                    delta_floor_window: null,
                    last_improvement_at: null,
                    gpu_hours: a.gpu_hours_spent,
                    floor_gain_per_gpu_h: null,
                    window_evals: 0,
                  }))).map((row) => (
                    <tr key={row.arm_id}>
                      <td className="mono" style={{ fontSize: 11.5 }}>{row.arm_id}</td>
                      <td><Tag color="blue">{row.engine_mode}</Tag></td>
                      <td><Tag status={row.status} /></td>
                      <td className="mono">R{row.round_idx}</td>
                      <td className="mono"><strong>{fmtScore(row.best_floor)}</strong></td>
                      <td className="mono">{fmtDelta(row.delta_floor_window)}</td>
                      <td className="mono">{fmtRelativeAgo(row.last_improvement_at)}</td>
                      <td className="mono">{row.gpu_hours.toFixed(2)}</td>
                      <td className="mono">
                        {row.floor_gain_per_gpu_h != null ? row.floor_gain_per_gpu_h.toFixed(3) : "—"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Disclosure>
        )}
      </div>

      {/* Sequence-Centric 3D Workbench */}
      <div className="target-workbench-split fw-workbench">
        <div className="candidate-rail-anchor">
        <aside className="candidate-rail" aria-label="唯一序列列表">
          <div className="candidate-rail-head">
            <div className="rail-head-row">
              <strong>
                唯一序列（{counts.total_unique} 条）
              </strong>
              <button
                type="button"
                className={"rail-family-toggle" + (groupByFamily ? " active" : "")}
                onClick={() => setGroupByFamily((v) => !v)}
                title="将同簇/同父本的点突变变体折叠为一组"
              >
                <Layers size={12} />
                <span>按家族折叠</span>
              </button>
            </div>

            <div className="fw-tier-pills" role="tablist" aria-label="验证层级切换">
              {(
                [
                  ["verified", `已验证 Floor (${counts.verified})`],
                  ["single", `初筛/补评 (${counts.single})`],
                  ["unscored", `未评测 (${counts.unscored})`],
                  ["audit", `拦截审计 (${counts.audit})`],
                ] as const
              ).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  role="tab"
                  aria-selected={tierView === k}
                  className={"fw-tier-pill" + (tierView === k ? " is-active" : "")}
                  onClick={() => setTierView(k)}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <SearchField
              value={query}
              onChange={setQuery}
              placeholder="搜序列键、簇、突变（如 Y60F）或臂…"
            />

            <div className="rail-filters">
              {([
                ["all", `本档全部 (${filteredSeqs.length})`],
                ["cif", "有 3D"],
                ["pae", "有 PAE"],
              ] as const).map(([k, lbl]) => (
                <button
                  key={k}
                  type="button"
                  className={"rail-filter-pill" + (assetFilter === k ? " active" : "")}
                  onClick={() => setAssetFilter(k)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {selectedOutsideList && detail && (
            <div className="rail-outside-banner">
              <span className="mono">当前聚焦 {detail.seq_key} 不在当前筛选档</span>
              <button
                type="button"
                onClick={() => {
                  const targetTier =
                    detail.eval_tier === "FLOOR_5S"
                      ? "verified"
                      : detail.eval_tier === "UNSCORED"
                        ? "unscored"
                        : detail.eval_tier === "AUDIT"
                          ? "audit"
                          : "single";
                  setTierView(targetTier);
                  setQuery("");
                  setAssetFilter("all");
                }}
              >
                切换至所在档
              </button>
            </div>
          )}

          <div className="candidate-rail-list">
            {seqsLoading && !allSeqs.length ? (
              <Empty loading>正在按唯一序列聚合候选…</Empty>
            ) : filteredSeqs.length === 0 ? (
              <Empty>当前层级暂无匹配序列</Empty>
            ) : familyGroups ? (
              familyGroups.map(({ familyKey, members, leader }) => {
                if (members.length === 1) return renderSeqCard(leader, false);
                const hasActive = members.some(
                  (m) => m.seq_key === selectedKey || m.seq_key === detail?.seq_key,
                );
                const isOpen = familyOpenState[familyKey] ?? hasActive;
                const bestVal = leader.floor ?? leader.partial_worst ?? leader.single_best;
                return (
                  <div
                    key={familyKey}
                    className={
                      "rail-family-group" +
                      (isOpen ? " is-open" : " is-collapsed") +
                      (hasActive && !isOpen ? " has-active" : "")
                    }
                  >
                    <button
                      type="button"
                      className="rail-family-head"
                      aria-expanded={isOpen}
                      onClick={() => toggleFamily(familyKey, isOpen)}
                    >
                      <span className="rail-family-title">
                        {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                        <strong className="mono">{familyKey}</strong>
                        <span className="rail-family-cnt">{members.length} 个变体</span>
                      </span>
                      <span className="mono rail-family-best">最佳 {fmtScore(bestVal)}</span>
                    </button>
                    {isOpen && members.map((m) => renderSeqCard(m, true))}
                  </div>
                );
              })
            ) : (
              filteredSeqs.map((s) => renderSeqCard(s, false))
            )}
          </div>
        </aside>
        </div>

        {/* Right 3D & Scientific Detail Panel */}
        <div className="workbench-main">
          {!detail && detailLoading ? (
            <Panel><Empty loading>正在加载唯一序列谱系与官方多种子详情…</Empty></Panel>
          ) : !activeCand || !detail ? (
            <Panel><Empty>请从左侧选择一条唯一序列以检视 3D 复合物与多种子明细</Empty></Panel>
          ) : (
            <>
              <Panel className="fw-detail-header">
                <div className="fw-detail-top">
                  <div>
                    <div className="eyebrow">
                      {activeCand.target_id} · 序列 {detail.seq_key} · 簇 {detail.cluster_id || "未聚类"} ·{" "}
                      {detail.aliases.length} 个生成别名
                    </div>
                    <h2 className="mono" style={{ fontSize: 16, marginTop: 4 }} title={activeCand.candidate_id}>
                      {middleEllipsis(activeCand.candidate_id, 18, 16)}
                    </h2>
                  </div>
                  <div className="actions">
                    {activeTier && <Tag color={activeTier.color}>{activeTier.label}</Tag>}
                    <Tag status={activeCand.retention_tier} />
                    {activeCand.diagnostic_sig && (
                      <Tag color={DIAG_COLOR[activeCand.diagnostic_sig] || "neutral"}>
                        {activeCand.diagnostic_sig}
                      </Tag>
                    )}
                    <IconButton
                      label="上一条序列"
                      disabled={activeIdx <= 0}
                      onClick={() => activeIdx > 0 && pickSequence(filteredSeqs[activeIdx - 1].seq_key)}
                    >
                      <ChevronLeft size={16} />
                    </IconButton>
                    <IconButton
                      label="下一条序列"
                      disabled={activeIdx < 0 || activeIdx >= filteredSeqs.length - 1}
                      onClick={() =>
                        activeIdx >= 0 &&
                        activeIdx < filteredSeqs.length - 1 &&
                        pickSequence(filteredSeqs[activeIdx + 1].seq_key)
                      }
                    >
                      <ChevronRight size={16} />
                    </IconButton>
                  </div>
                </div>

                <div className="detail-metrics">
                  <Stat
                    label={detail.is_verified_floor ? "官方 5-Seed Floor" : detail.n_seeds >= 2 ? `部分复评最差 (${detail.n_seeds}/5)` : "单种子初筛（非 Floor）"}
                    value={fmtScore(detail.floor ?? detail.partial_worst ?? detail.single_best)}
                  />
                  <Stat
                    label="单种子最高"
                    value={fmtScore(detail.single_best)}
                  />
                  <Stat
                    label="有效复评种子"
                    value={`${detail.n_official_seeds || detail.n_seeds} / 5`}
                    note="官方随机种子 42–46"
                  />
                  <Stat
                    label="序列长度 / 别名"
                    value={`${activeSeqLen} aa`}
                    note={`${detail.aliases.length} 条记录归并`}
                  />
                </div>
              </Panel>

              <div className="viewer-layout">
                <MolstarViewer
                  cifRelpath={activeCand.cif_relpath}
                  label={`${activeCand.target_id} · ${detail.seq_key}`}
                  tierLabel={activeTier?.label || "ESMFold2 fp32"}
                  dark={dark}
                />

                <aside className="viewer-sidebar">
                  <div className="scientific-status">
                    <span className="eyebrow">
                      <ShieldCheck size={12} style={{ display: "inline", marginRight: 4 }} />
                      门禁与谱系留痕
                    </span>
                    <div className="fw-gate-badges">
                      <Tag color={activeCand.t0_pass ? "green" : "red"}>
                        G0 {activeCand.t0_pass ? "PASS" : "BLOCKED"}
                      </Tag>
                      {detail.mutations.length > 0 && (
                        <Tag color="amber">相对父本 {detail.mutations.length} 处突变</Tag>
                      )}
                      {activeCand.rejection_reasons_list?.map((r) => (
                        <Tag key={r} color="red">{r}</Tag>
                      ))}
                    </div>

                    <dl className="fw-lineage-dl">
                      <dt>父本序列</dt>
                      <dd>
                        {detail.parent ? (
                          <button
                            type="button"
                            className="fw-lineage-link mono"
                            title={detail.parent.candidate_id}
                            onClick={() => pickSequence(detail.parent!.seq_key)}
                          >
                            <GitBranch size={12} />
                            <span>
                              {detail.parent.seq_key} ({middleEllipsis(detail.parent.candidate_id, 8, 8)})
                            </span>
                          </button>
                        ) : (
                          <span className="mono fw-muted">起始模板 / 从头生成</span>
                        )}
                      </dd>

                      {detail.mutations.length > 0 && (
                        <>
                          <dt>突变位点</dt>
                          <dd className="mono fw-mut-summary">{detail.mutations.join(", ")}</dd>
                        </>
                      )}

                      {detail.children.length > 0 && (
                        <>
                          <dt>衍生子代 ({detail.children.length})</dt>
                          <dd className="fw-children-chips">
                            {detail.children.slice(0, 6).map((ch) => (
                              <button
                                key={ch.seq_key}
                                type="button"
                                className="fw-child-chip mono"
                                title={`${ch.candidate_id} · ${ch.mutations.join(",") || "同长"}`}
                                onClick={() => pickSequence(ch.seq_key)}
                              >
                                {ch.mutations.length ? ch.mutations.slice(0, 2).join(",") : ch.seq_key.slice(0, 6)}{" "}
                                <b>{fmtScore(ch.floor ?? ch.single_best, 3)}</b>
                              </button>
                            ))}
                          </dd>
                        </>
                      )}
                    </dl>
                  </div>

                  {/* Multi-seed official scores + G3 assembly/glycan status */}
                  <div className="multiseed-block">
                    <span className="eyebrow">
                      <abbr title="ESMFold2 官方复评随机种子（42–46），区别于目录起始模板 (-seed-NN) 和 MPNN 采样号 (-sNN)">
                        官方复评种子与 G3 明细
                      </abbr>{" "}
                      ({detail.predictions.length} 种子)
                    </span>
                    {detail.predictions.length === 0 ? (
                      <div className="fw-muted" style={{ fontSize: 12 }}>
                        暂无官方 ESMFold2 评分（处于待测或 T0 拦截状态）
                      </div>
                    ) : (
                      <div className="multiseed-list">
                        {detail.predictions.map((p) => {
                          const g3 = p.g3_status || p.assembly_status || "NOT_EVALUATED";
                          return (
                            <div key={`${p.seed}-${p.prediction_id}`} className="multiseed-chip">
                              <span className="multiseed-seed mono">S{p.seed}</span>
                              <span className="multiseed-metrics mono">
                                <strong>{fmtScore(p.ipsae_min)}</strong>
                                <span className="fw-muted">
                                  {" "}T→B {fmtScore(p.ipsae_t_to_b, 3)} / B→T {fmtScore(p.ipsae_b_to_t, 3)}
                                </span>
                              </span>
                              <span className="multiseed-right">
                                <Tag
                                  color={
                                    g3 === "PASS" ? "green" : g3 === "CLASH" || g3 === "FAIL" ? "red" : "neutral"
                                  }
                                >
                                  {g3 === "PASS"
                                    ? p.glycan_min_dist_a != null
                                      ? `G3 ✓ ${p.glycan_min_dist_a.toFixed(1)}Å`
                                      : "G3 ✓"
                                    : g3 === "CLASH" || g3 === "FAIL"
                                      ? `碰撞(${p.clash_pairs ?? "!"})`
                                      : "未测 G3"}
                                </Tag>
                                <span
                                  className="mono fw-recomp-delta"
                                  title="独立零 GPU ipSAE_min 复算误差（门禁 < 1e-5）"
                                >
                                  {p.independent_delta != null ? `Δ${p.independent_delta.toExponential(0)}` : ""}
                                </span>
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                </aside>
              </div>

              {/* Sequence Block with .fw-mut Mutation Highlighting */}
              <Panel
                title={`氨基酸序列 (${activeSeqLen} aa)`}
                subtitle={
                  detail.mutations.length
                    ? `琥珀高亮为相对父本的 ${detail.mutations.length} 处突变位点（${detail.mutations.join(", ")}）`
                    : "完整绑定体序列（每 10 个残基分块）"
                }
                action={
                  <Button variant="outline" size="sm" onClick={() => void copySequence(activeCand.sequence)}>
                    {copied ? <Check size={14} /> : <Copy size={14} />}
                    <span>{copied ? "已复制" : "复制序列"}</span>
                  </Button>
                }
              >
                <div className="sequence-grid mono">
                  {Array.from({ length: Math.ceil(activeCand.sequence.length / 10) }, (_, blockIdx) => {
                    const startPos = blockIdx * 10 + 1;
                    const chunk = activeCand.sequence.slice(blockIdx * 10, blockIdx * 10 + 10);
                    return (
                      <div key={blockIdx} className="seq-chunk">
                        <span className="seq-pos">{startPos}</span>
                        <span>
                          {chunk.split("").map((aa, offset) => {
                            const pos = startPos + offset;
                            const isMut = mutatedPosSet.has(pos);
                            return isMut ? (
                              <mark key={pos} className="fw-mut" title={`第 ${pos} 位相对父本突变`}>
                                {aa}
                              </mark>
                            ) : (
                              <span key={pos}>{aa}</span>
                            );
                          })}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </Panel>

              {/* Full Alias & Audit Lineage Disclosure (Zero-Silent-Drop Transparency) */}
              <Disclosure
                title={`生成别名与审计留痕（${detail.aliases.length} 条记录归并至唯一序列 ${detail.seq_key}）`}
                defaultOpen={detail.aliases.length > 1 && detail.eval_tier === "AUDIT"}
              >
                <div className="fw-table-wrap">
                  <table className="fw-table">
                    <thead>
                      <tr>
                        <th>Candidate ID</th>
                        <th>所属臂 / 引擎</th>
                        <th>T0 门禁</th>
                        <th>保留层级</th>
                        <th>拦截原因 / 诊断</th>
                        <th>生成时间</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.aliases.map((al) => (
                        <tr key={al.candidate_id}>
                          <td className="mono" style={{ fontSize: 11.5 }} title={al.candidate_id}>
                            {middleEllipsis(al.candidate_id, 14, 12)}
                          </td>
                          <td className="mono" style={{ fontSize: 11.5 }}>
                            {al.arm_id} · {al.engine_mode}
                          </td>
                          <td>
                            <Tag color={al.t0_pass ? "green" : "red"}>
                              {al.t0_pass ? "T0 PASS" : "T0 BLOCK"}
                            </Tag>
                          </td>
                          <td><Tag status={al.retention_tier} /></td>
                          <td className="mono" style={{ fontSize: 11 }}>
                            {al.rejection_reasons_list.length
                              ? al.rejection_reasons_list.join(", ")
                              : al.diagnostic_sig || "—"}
                          </td>
                          <td className="mono" style={{ fontSize: 11 }}>{fmtTime(al.created_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Disclosure>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

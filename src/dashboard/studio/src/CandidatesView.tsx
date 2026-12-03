import { useEffect, useMemo, useState } from "react";
import { Check, ChevronLeft, ChevronRight, Copy, GitBranch, ShieldCheck } from "lucide-react";
import { Button, Empty, IconButton, Panel, SearchField, Stat, Tag, useToast } from "./ui";
import {
  useApiResource,
  type CandidateDetail,
  type CandidateRow,
  type FlywheelArm,
  type TargetSummary,
} from "./api";
import { fmtScore, tone } from "./domain";
import { MolstarViewer } from "./MolstarViewer";

const DIAG_COLOR: Record<string, string> = {
  NO_CONTACT: "amber",
  CLASH_LOW_CONF: "red",
  UNFOLDED_DOMAIN: "red",
  INTERFACE_SLIP: "amber",
  SEED_SPIKE: "amber",
};

function chunkSequence(seq: string, size = 10): string[] {
  const out: string[] = [];
  for (let i = 0; i < seq.length; i += size) out.push(seq.slice(i, i + size));
  return out;
}

export function CandidatesView({
  targets,
  selectedTarget,
  onChangeTarget,
  initialCandidateId,
  dark,
  epoch,
}: {
  targets: TargetSummary[];
  selectedTarget: string;
  onChangeTarget: (t: string) => void;
  initialCandidateId?: string;
  dark: boolean;
  epoch: number;
}) {
  const toast = useToast();
  const [query, setQuery] = useState("");
  const [fwFilter, setFwFilter] = useState<"all" | "cif" | "multiseed" | "pae">("all");
  const [selectedCid, setSelectedCid] = useState<string>(initialCandidateId || "");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (initialCandidateId) setSelectedCid(initialCandidateId);
  }, [initialCandidateId]);

  const { data: armsData } = useApiResource<{ arms: FlywheelArm[] }>("/api/flywheel/arms", 15000, epoch);
  const { data: candsData, loading: candsLoading } = useApiResource<{ target_id: string; candidates: CandidateRow[] }>(
    `/api/flywheel/candidates?target=${encodeURIComponent(selectedTarget)}&limit=200`,
    15000,
    epoch,
  );

  const activeTargetMeta = useMemo(
    () => targets.find((t) => t.target_id === selectedTarget) || null,
    [targets, selectedTarget],
  );

  const targetArms = useMemo(
    () => (armsData?.arms || []).filter((a) => a.target_id === selectedTarget),
    [armsData, selectedTarget],
  );

  const allCands = candsData?.candidates || [];
  const filteredCandidates = useMemo(() => {
    const q = query.trim().toLowerCase();
    return allCands.filter((c) => {
      if (fwFilter === "cif" && !c.has_cif) return false;
      if (fwFilter === "multiseed" && c.n_seeds < 2) return false;
      if (fwFilter === "pae" && !c.has_pae) return false;
      if (!q) return true;
      return (
        c.candidate_id.toLowerCase().includes(q) ||
        (c.cluster_id || "").toLowerCase().includes(q) ||
        c.arm_id.toLowerCase().includes(q) ||
        c.sequence.toLowerCase().includes(q)
      );
    });
  }, [allCands, query, fwFilter]);

  useEffect(() => {
    if (!filteredCandidates.length) return;
    if (!selectedCid || !filteredCandidates.some((c) => c.candidate_id === selectedCid)) {
      const firstWithCif = filteredCandidates.find((c) => c.has_cif) || filteredCandidates[0];
      setSelectedCid(firstWithCif.candidate_id);
    }
  }, [filteredCandidates, selectedCid]);

  const activeIdx = useMemo(
    () => filteredCandidates.findIndex((c) => c.candidate_id === selectedCid),
    [filteredCandidates, selectedCid],
  );
  const activeCand = activeIdx >= 0 ? filteredCandidates[activeIdx] : null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input,textarea,[contenteditable]")) return;
      if (e.key.toLowerCase() === "j" && activeIdx >= 0 && activeIdx < filteredCandidates.length - 1) {
        setSelectedCid(filteredCandidates[activeIdx + 1].candidate_id);
      } else if (e.key.toLowerCase() === "k" && activeIdx > 0) {
        setSelectedCid(filteredCandidates[activeIdx - 1].candidate_id);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [activeIdx, filteredCandidates]);

  const { data: detail } = useApiResource<CandidateDetail>(
    selectedCid ? `/api/flywheel/candidate?id=${encodeURIComponent(selectedCid)}` : null,
    20000,
    epoch,
  );

  const seqChunks = useMemo(
    () => (activeCand?.sequence ? chunkSequence(activeCand.sequence, 10) : []),
    [activeCand?.sequence],
  );

  const copySeq = async (seq: string) => {
    try {
      await navigator.clipboard.writeText(seq);
      setCopied(true);
      toast("氨基酸序列已复制");
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      toast("复制失败", true);
    }
  };

  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">TARGET EXPLORER · DUAL ENGINE &amp; 3D</div>
          <h1>研究靶点与 3D 复合物浏览</h1>
          <p>七赛道全量候选谱系、双轨精修臂参数与离线 Mol* 三维结构交互检查</p>
        </div>
        {activeTargetMeta?.calibrated_vram_gb && (
          <div className="actions">
            <Tag color="blue">校准显存 {activeTargetMeta.calibrated_vram_gb} GB</Tag>
            {activeTargetMeta.ctrl_ipsae_min != null && (
              <Tag color="neutral">天然对照 {fmtScore(activeTargetMeta.ctrl_ipsae_min)}</Tag>
            )}
          </div>
        )}
      </div>

      {/* Horizontal 7-Target Card Selector */}
      <div className="target-overview">
        {targets.map((t) => {
          const scoreVal = t.best_floor ?? t.best_single;
          const cCount = t.candidates ?? 0;
          const l0Count = t.l0_count ?? t.with_cif ?? 0;
          return (
            <Button
              key={t.target_id}
              variant="ghost"
              className={"target-card " + (selectedTarget === t.target_id ? "selected" : "")}
              onClick={() => {
                onChangeTarget(t.target_id);
                setSelectedCid("");
              }}
            >
              <div className="target-card-top">
                <span className="target-monogram">{t.target_id.slice(0, 2)}</span>
                <strong>{t.target_id}</strong>
                <span className="mini-chip">{t.molecule_type}</span>
                <i className={t.active_arms > 0 ? "enabled-dot" : "quiet-dot"} />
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
                校准显存 {t.calibrated_vram_gb ?? "—"}G · {t.len_min ?? 40}-{t.len_max ?? 150}aa
              </small>
            </Button>
          );
        })}
      </div>

      <div className="section-heading">
        <div>
          <h2>
            {selectedTarget} <span className="light-label">双引擎与候选探索工作台</span>
          </h2>
          <p>
            共 {allCands.length} 条记录（3D 结构 {allCands.filter((c) => c.has_cif).length} · PAE {allCands.filter((c) => c.has_pae).length}）· 键盘 J / K 快速切换候选
          </p>
        </div>
      </div>

      {/* Dual Engine Arms Strip */}
      {targetArms.length > 0 && (
        <section className="fw-arms-grid" style={{ marginBottom: 18 }} aria-label="靶点双引擎研究臂">
          {targetArms.map((arm) => {
            const recipe = arm.recipe || {};
            return (
              <Panel key={arm.arm_id} className="fw-arm-card">
                <div className="fw-arm-top">
                  <div className="min-w-0">
                    <strong className="mono fw-arm-id">{arm.arm_id}</strong>
                    <div className="fw-subcell">
                      {arm.engine_mode} · 第 {arm.round_idx} 轮
                    </div>
                  </div>
                  <Tag color={tone(arm.status)}>{arm.status}</Tag>
                </div>
                <div className="fw-arm-metrics mono">
                  <span>Single <strong>{fmtScore(arm.best_single_score)}</strong></span>
                  <span>Floor <strong>{fmtScore(arm.best_floor_score)}</strong></span>
                  <span>UCB <strong>{Number(arm.priority_ucb || 0).toFixed(3)}</strong></span>
                  <span>GPU·h <strong>{Number(arm.gpu_hours_spent || 0).toFixed(2)}</strong></span>
                </div>
                <div className="fw-arm-recipe">
                  {recipe.partial_fraction != null && <Tag color="blue">t={recipe.partial_fraction}</Tag>}
                  {recipe.mpnn_count != null && <Tag color="neutral">{recipe.mpnn_count} MPNN</Tag>}
                  {recipe.n_sites != null && <Tag color="blue">{recipe.n_sites}-site CDR</Tag>}
                  {recipe.max_rounds != null && <Tag color="neutral">≤{recipe.max_rounds}R</Tag>}
                </div>
              </Panel>
            );
          })}
        </section>
      )}

      {/* Pixel-Aligned Split Workbench: Left Rail Stretches to Exact Right Panel Height */}
      <div className="target-workbench-split">
        <div className="candidate-rail-anchor">
          <Panel className="candidate-rail" title={`候选列表 (${filteredCandidates.length})`}>
            <SearchField value={query} onChange={setQuery} placeholder="搜索 ID / 簇 / Arm / 序列…" />
            <div className="rail-filters">
              {(
                [
                  ["all", "全部"],
                  ["cif", "有 3D"],
                  ["pae", "有 PAE"],
                  ["multiseed", "多种子"],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  className={"rail-filter-pill " + (fwFilter === k ? "active" : "")}
                  onClick={() => setFwFilter(k)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="candidate-rail-list">
              {candsLoading && !candsData ? (
                <Empty loading>正在加载候选列表…</Empty>
              ) : !filteredCandidates.length ? (
                <Empty>没有匹配的候选</Empty>
              ) : (
                filteredCandidates.map((c) => {
                  const isSel = c.candidate_id === selectedCid;
                  return (
                    <button
                      key={c.candidate_id}
                      type="button"
                      className={"candidate-rail-item " + (isSel ? "selected" : "")}
                      onClick={() => setSelectedCid(c.candidate_id)}
                    >
                      <div className="rail-item-top">
                        <strong className="mono" title={c.candidate_id}>{c.candidate_id}</strong>
                        <span className="rail-score mono">{fmtScore(c.ipsae_worst ?? c.ipsae_best)}</span>
                      </div>
                      <div className="rail-item-meta">
                        <span className="rail-epitope mono">{c.cluster_id || c.arm_id}</span>
                        <span className="rail-metric mono">
                          {c.n_seeds}s · pLDDT {fmtScore(c.plddt_mean, 1)}
                        </span>
                      </div>
                      <div className="rail-item-gates">
                        {c.has_cif && <Tag color="green">CIF</Tag>}
                        {c.has_pae && <Tag color="blue">PAE</Tag>}
                        {!c.has_cif && <Tag color="neutral">待测</Tag>}
                        {c.diagnostic_sig && <Tag color={DIAG_COLOR[c.diagnostic_sig] || "neutral"}>{c.diagnostic_sig}</Tag>}
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </Panel>
        </div>

        <div className="target-detail-main">
          {!activeCand ? (
            <Panel>
              <Empty>请在左侧选择一个候选以查看 3D 结构与多 Seed 评测详情</Empty>
            </Panel>
          ) : (
            <Panel className="candidate-focus">
              <div className="candidate-heading">
                <div>
                  <div className="eyebrow">
                    {activeCand.target_id} · {activeCand.arm_id} · 簇 {activeCand.cluster_id || "—"}
                  </div>
                  <h2 className="mono">{activeCand.candidate_id}</h2>
                </div>
                <div className="actions">
                  <Tag status={activeCand.retention_tier} />
                  {activeCand.diagnostic_sig && (
                    <Tag color={DIAG_COLOR[activeCand.diagnostic_sig] || "neutral"}>
                      {activeCand.diagnostic_sig}
                    </Tag>
                  )}
                  <IconButton
                    label="上一个设计 (K)"
                    disabled={activeIdx <= 0}
                    onClick={() => activeIdx > 0 && setSelectedCid(filteredCandidates[activeIdx - 1].candidate_id)}
                  >
                    <ChevronLeft size={18} />
                  </IconButton>
                  <IconButton
                    label="下一个设计 (J)"
                    disabled={activeIdx < 0 || activeIdx >= filteredCandidates.length - 1}
                    onClick={() =>
                      activeIdx >= 0 &&
                      activeIdx < filteredCandidates.length - 1 &&
                      setSelectedCid(filteredCandidates[activeIdx + 1].candidate_id)
                    }
                  >
                    <ChevronRight size={18} />
                  </IconButton>
                </div>
              </div>

              <div className="candidate-visual-grid">
                <div>
                  <MolstarViewer
                    cifRelpath={detail?.candidate?.cif_relpath || activeCand.cif_relpath}
                    label={`${selectedTarget} · ${activeCand.candidate_id}`}
                    tierLabel={`ESMFold2 fp32 · ${activeCand.n_seeds} Seed(s)`}
                    dark={dark}
                  />
                </div>

                <aside className="score-panel">
                  <div className="main-score">
                    <span>官方 ESMFold2 ipSAE_min {activeCand.n_seeds > 1 ? "(Worst Floor)" : ""}</span>
                    <strong className="mono">{fmtScore(activeCand.ipsae_worst ?? activeCand.ipsae_best)}</strong>
                    <small className="mono">
                      Best {fmtScore(activeCand.ipsae_best)} · Mean {fmtScore(activeCand.ipsae_mean)} · {activeCand.n_seeds} Seed(s)
                    </small>
                  </div>

                  <div className="score-pair">
                    <Stat label="单体 pLDDT" value={activeCand.plddt_mean != null ? activeCand.plddt_mean.toFixed(1) : "—"} />
                    <Stat
                      label="峰值 VRAM"
                      value={activeCand.max_peak_vram_mb ? (activeCand.max_peak_vram_mb / 1024).toFixed(1) : "—"}
                      unit={activeCand.max_peak_vram_mb ? "GB" : undefined}
                    />
                    <Stat
                      label="单次折叠耗时"
                      value={activeCand.avg_inference_sec ? activeCand.avg_inference_sec.toFixed(1) : "—"}
                      unit={activeCand.avg_inference_sec ? "s" : undefined}
                    />
                    <Stat label="序列长度 / 轮次" value={`${activeCand.seq_len}`} unit={`aa · R${activeCand.generation_round}`} />
                  </div>

                  {(detail?.predictions || []).length > 0 && (
                    <div className="multiseed-summary">
                      <div className="multiseed-head">
                        <span>官方多种子与独立复算明细</span>
                        <Tag color="neutral">{detail!.predictions.length} seeds</Tag>
                      </div>
                      <div className="multiseed-list">
                        {detail!.predictions.map((p) => (
                          <div className="multiseed-chip" key={p.prediction_id}>
                            <span className="multiseed-seed mono">seed {p.seed}</span>
                            <span className="multiseed-vals mono">
                              min {fmtScore(p.ipsae_min)}
                              {p.ipsae_t_to_b != null ? ` · T→B ${fmtScore(p.ipsae_t_to_b, 3)} / B→T ${fmtScore(p.ipsae_b_to_t, 3)}` : ""}
                            </span>
                            {p.independent_delta != null && (
                              <span className="mono">|Δ| {p.independent_delta.toExponential(0)}</span>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="scientific-status">
                    <h3>
                      <ShieldCheck size={16} />
                      谱系与门禁留痕
                    </h3>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }}>
                      <Tag status={activeCand.t0_pass ? "PASS" : "FAIL"}>
                        G0/T0 {activeCand.t0_pass ? "通过" : "拦截"}
                      </Tag>
                      {activeCand.has_cif && <Tag color="green">L0 CIF 已存档</Tag>}
                      {activeCand.has_pae && <Tag color="blue">uint8 PAE 可精修</Tag>}
                      {activeCand.parent_cid && (
                        <Tag color="blue">
                          <GitBranch size={11} style={{ marginRight: 3 }} />
                          父本 {activeCand.parent_cid}
                        </Tag>
                      )}
                      {(activeCand.rejection_reasons_list || []).map((r) => (
                        <Tag key={r} color="red">{r}</Tag>
                      ))}
                    </div>
                  </div>
                </aside>
              </div>
            </Panel>
          )}
        </div>
      </div>

      {/* Standalone Full-Width Sequence Panel using original .sequence-grid 10-aa numbered blocks (NO box-in-box!) */}
      {activeCand && (
        <div style={{ marginTop: 18 }}>
          <Panel
            title="设计氨基酸序列"
            subtitle={`${activeCand.sequence.length} aa · 骨架 ${activeCand.parent_backbone_id} · ${activeCand.arm_id}`}
            action={
              <Button variant="ghost" onClick={() => void copySeq(activeCand.sequence)}>
                {copied ? <Check size={15} /> : <Copy size={15} />}
                <span>{copied ? "已复制" : "复制序列"}</span>
              </Button>
            }
          >
            <div className="sequence-grid">
              {seqChunks.map((chunk, idx) => (
                <div key={idx} className="seq-block">
                  <span className="seq-pos">{idx * 10 + 1}</span>
                  <code>{chunk}</code>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}
    </>
  );
}

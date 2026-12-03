import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Layers, Search, X, Zap } from "lucide-react";
import { Button, Empty, Panel, Segments, Tag } from "./ui";
import {
  fetchJson,
  useApiResource,
  type MemoryOverview,
  type RecallResult,
} from "./api";
import { fmtTime } from "./domain";
import {
  buildConceptDetail,
  buildHoronGraph,
  buildNeighborhood,
} from "./horon/adapter";
import {
  assignClusterMeta,
  buildClusterGraph,
  CLUSTER_AUTO_THRESHOLD,
  COMPACT_NODE_THRESHOLD,
  extractTargetOptions,
  filterGraph,
  type DensityMode,
  type RoleFilter,
} from "./horon/graphScale";
import { generateSyntheticMemory } from "./horon/synthetic";
import GalaxyView from "./horon/GalaxyView";
import ClusterGraphView from "./horon/ClusterGraphView";
import DissectionView from "./horon/DissectionView";
import InspectorSidebar from "./horon/InspectorSidebar";
import "./horon/horon.css";

type HoronMode = "galaxy" | "dissection" | "audit";

const KIND_LABEL: Record<string, string> = {
  guardrail: "工程护栏",
  recipe: "精修配方",
  principle: "科研原则",
  failure_sig: "故障诊断",
};

const ROLE_FILTERS: [RoleFilter, string][] = [
  ["ALL", "全部"],
  ["guard", "守卫"],
  ["sensor", "传感器"],
  ["recipe", "配方"],
  ["principle", "原则/诊断"],
];

const QUICK_QUERIES = [
  "TFR1 二聚体跑 ESMFold2 爆显存怎么处理",
  "VHH 局部界面 PAE 偏高如何精修与早停",
  "为什么不能用 MPNN NLL 提前剪枝",
  "如何判断 Arm 是否收敛停臂",
];

function readDemoNodeCount(): number {
  if (typeof window === "undefined") return 0;
  try {
    const raw = new URLSearchParams(window.location.search).get("demo_nodes");
    const n = raw ? Number(raw) : 0;
    return Number.isFinite(n) && n >= 20 && n <= 600 ? Math.round(n) : 0;
  } catch {
    return 0;
  }
}

export function MemoryView({ dark, epoch }: { dark: boolean; epoch: number }) {
  const demoCount = useMemo(readDemoNodeCount, []);
  const { data: liveMem, loading } = useApiResource<MemoryOverview>(
    demoCount > 0 ? null : "/api/memory/overview",
    15000,
    epoch,
  );
  const mem = useMemo(
    () => (demoCount > 0 ? generateSyntheticMemory(demoCount) : liveMem),
    [demoCount, liveMem],
  );

  const [mode, setMode] = useState<HoronMode>("galaxy");
  const [focalId, setFocalId] = useState<number | null>(null);
  const [inspectedId, setInspectedId] = useState<number | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorWidth, setInspectorWidth] = useState(380);

  // Scalability scope, filter & density controls
  const [roleFilter, setRoleFilter] = useState<RoleFilter>("ALL");
  const [targetFilter, setTargetFilter] = useState<string>("ALL");
  const [densityMode, setDensityMode] = useState<DensityMode>("auto");
  const [activeClusterKey, setActiveClusterKey] = useState<string | null>(null);
  const [recallOnly, setRecallOnly] = useState(false);

  const [query, setQuery] = useState("");
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [recalling, setRecalling] = useState(false);
  const [recallRes, setRecallRes] = useState<RecallResult | null>(null);
  const [recallErr, setRecallErr] = useState("");

  const searchRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const concepts = mem?.concepts ?? [];
  const recallHits = recallRes?.hits;

  const fullGraph = useMemo(() => buildHoronGraph(mem, recallHits), [mem, recallHits]);
  const targetOptions = useMemo(() => extractTargetOptions(fullGraph.nodes), [fullGraph.nodes]);

  const filteredGraph = useMemo(
    () =>
      filterGraph(fullGraph, {
        target: targetFilter,
        role: roleFilter,
        clusterKey: activeClusterKey,
        recallOnly: Boolean(recallRes) && recallOnly,
      }),
    [fullGraph, targetFilter, roleFilter, activeClusterKey, recallRes, recallOnly],
  );

  // Decide whether to show Cluster Hub cards vs flat Studio concept cards
  const useClusterView =
    !activeClusterKey &&
    !(Boolean(recallRes) && recallOnly) &&
    (densityMode === "cluster" ||
      (densityMode === "auto" && filteredGraph.nodes.length > CLUSTER_AUTO_THRESHOLD));

  const clusterGraph = useMemo(
    () => (useClusterView ? buildClusterGraph(filteredGraph) : null),
    [useClusterView, filteredGraph],
  );

  const activeClusterLabel = useMemo(() => {
    if (!activeClusterKey) return null;
    const sample = fullGraph.nodes.find((n) => assignClusterMeta(n).key === activeClusterKey);
    return sample ? assignClusterMeta(sample).label : activeClusterKey;
  }, [activeClusterKey, fullGraph.nodes]);

  const effectiveFocalId = focalId ?? inspectedId ?? concepts[0]?.id ?? null;

  const inspectedConcept = useMemo(
    () => buildConceptDetail(mem, inspectedId, recallHits),
    [mem, inspectedId, recallHits],
  );

  const neighborhood = useMemo(
    () => (mode === "dissection" ? buildNeighborhood(mem, effectiveFocalId, recallHits) : null),
    [mem, mode, effectiveFocalId, recallHits],
  );

  const localMatches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return [];
    const results: { id: number; name: string; snippet: string; field: string }[] = [];
    for (const c of concepts) {
      if (c.name.toLowerCase().includes(q)) {
        results.push({ id: c.id, name: c.name, snippet: c.when_to_read, field: "名称" });
      } else if (c.tags.some((t) => t.toLowerCase().includes(q))) {
        results.push({
          id: c.id,
          name: c.name,
          snippet: c.tags.map((t) => `#${t}`).join(" "),
          field: "标签",
        });
      } else if (c.when_to_read.toLowerCase().includes(q)) {
        results.push({ id: c.id, name: c.name, snippet: c.when_to_read, field: "何时阅读" });
      } else if (c.content.toLowerCase().includes(q)) {
        results.push({ id: c.id, name: c.name, snippet: c.content.slice(0, 96), field: "正文" });
      }
    }
    return results.slice(0, 8);
  }, [concepts, query]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setDropdownOpen(false);
        setInspectorOpen(false);
        setInspectedId(null);
      } else if (
        e.key === "/" &&
        !(e.target as HTMLElement)?.closest("input,textarea,[contenteditable]")
      ) {
        e.preventDefault();
        inputRef.current?.focus();
        setDropdownOpen(true);
      }
    };
    const onDocClick = (e: MouseEvent) => {
      if (searchRef.current && !searchRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    document.addEventListener("mousedown", onDocClick);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("mousedown", onDocClick);
    };
  }, []);

  const openInspector = useCallback((id: number) => {
    setInspectedId(id);
    setInspectorOpen(true);
  }, []);

  const enterDissection = useCallback((id: number) => {
    setFocalId(id);
    setInspectedId(id);
    setInspectorOpen(true);
    setMode("dissection");
    setDropdownOpen(false);
  }, []);

  const handleNavigate = useCallback(
    (id: number) => {
      setInspectedId(id);
      setInspectorOpen(true);
      if (mode === "dissection") setFocalId(id);
    },
    [mode],
  );

  const runRecall = async (offline: boolean, explicitQuery?: string) => {
    const q = (explicitQuery ?? query).trim() || QUICK_QUERIES[0];
    if (explicitQuery != null) setQuery(explicitQuery);
    setDropdownOpen(false);
    setRecalling(true);
    setRecallErr("");
    try {
      let res: RecallResult;
      if (demoCount > 0 && mem) {
        // Offline synthetic scoring for ?demo_nodes=N visual stress verification
        const tokens = q.toLowerCase().split(/\s+/).filter(Boolean);
        const scored = mem.concepts
          .map((c) => {
            const hay = `${c.name} ${c.target_id ?? ""} ${c.when_to_read} ${c.tags.join(" ")}`.toLowerCase();
            let hits = 0;
            for (const tok of tokens) if (hay.includes(tok)) hits += 1;
            const bonus = c.target_id && q.toUpperCase().includes(c.target_id) ? 0.45 : 0;
            const score = Math.min(0.95, Number((0.12 + hits * 0.14 + bonus).toFixed(2)));
            return { c, score };
          })
          .sort((a, b) => b.score - a.score)
          .slice(0, 6);
        res = {
          query: q,
          engine: offline ? "bm25-demo" : "jev-demo",
          model: mem.jev.model,
          hops: 1,
          hits: scored.map(({ c, score }, idx) => ({
            id: c.id,
            name: c.name,
            kind: c.kind,
            role: c.role,
            target_id: c.target_id,
            score: idx < 3 ? Math.max(0.42, score) : score,
            hop: idx < 3 ? 1 : 2,
            when_to_read: c.when_to_read,
            content: c.content,
            tags: c.tags,
          })),
        };
      } else {
        res = await fetchJson<RecallResult>(
          `/api/memory/recall?q=${encodeURIComponent(q)}&offline=${offline ? "1" : "0"}`,
        );
      }
      setRecallRes(res);
      // On large knowledge graphs (>48 nodes), automatically narrow to the crisp 1-hop recall subgraph
      if (concepts.length > CLUSTER_AUTO_THRESHOLD) {
        setRecallOnly(true);
        setActiveClusterKey(null);
      }
      if (res.hits.length > 0) {
        setInspectedId(res.hits[0].id);
        setFocalId(res.hits[0].id);
        setInspectorOpen(true);
      }
    } catch (e) {
      setRecallErr(e instanceof Error ? e.message : "召回请求失败");
    } finally {
      setRecalling(false);
    }
  };

  if (loading && !mem) {
    return (
      <Panel title="Horon 记忆图谱">
        <Empty loading>正在加载 Horon 可执行概念图谱…</Empty>
      </Panel>
    );
  }

  const jev = mem?.jev;
  const litRecallCount = (recallHits ?? []).filter((h) => h.score >= 0.35).length;

  const activeTierLabel = useClusterView
    ? `簇聚合 · ${clusterGraph?.clusters.length ?? 0} 簇`
    : filteredGraph.nodes.length > COMPACT_NODE_THRESHOLD
      ? `紧凑胶囊 · ${filteredGraph.nodes.length} 卡`
      : `完整卡片 · ${filteredGraph.nodes.length} 卡`;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="page-heading">
        <div>
          <div className="eyebrow">HORON MEMORY · KNOWLEDGE GRAPH &amp; SAG2-JEV</div>
          <h1>Horon 记忆图谱</h1>
          <p>
            可拖拽概念节点与神经抑制回路 · 支持百级概念自动簇聚合与胶囊 LOD · 发起 SAG2-JEV 情境召回聚焦关联子图
          </p>
        </div>
        <div className="actions">
          {demoCount > 0 && <Tag color="amber">压力预览 ({demoCount} 节点)</Tag>}
          {jev && (
            <span
              className="horon-jev-pill"
              style={{
                height: 28,
                display: "inline-flex",
                alignItems: "center",
                gap: 7,
                padding: "0 10px",
                borderRadius: 7,
                border: "1px solid var(--border)",
                background: "var(--card)",
                fontSize: 12,
                color: "var(--muted-foreground)",
              }}
            >
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: "50%",
                  background: jev.enabled ? "#10b981" : "var(--muted-foreground)",
                }}
              />
              <span className="mono">{jev.model}</span>
            </span>
          )}
        </div>
      </div>

      <div className={`horon-root ${dark ? "is-dark" : ""} ${mode === "audit" ? "is-audit" : ""}`}>
        {/* Unified Protein Studio Topbar */}
        <header className="horon-topbar">
          <div className="horon-topbar-left">
            <Segments
              value={mode}
              onChange={(v) => {
                const next = v as HoronMode;
                if (next === "dissection" && focalId == null && concepts.length > 0) {
                  const pick = inspectedId ?? concepts[0].id;
                  setFocalId(pick);
                  setInspectedId(pick);
                }
                if (next === "audit") setInspectorOpen(false);
                setMode(next);
              }}
              ariaLabel="Horon 视图切换"
              items={[
                ["galaxy", "全局图谱"],
                ["dissection", "邻域聚焦"],
                ["audit", `清单与审计 (${concepts.length})`],
              ]}
            />
          </div>

          {/* Search + SAG2-JEV Recall */}
          <div className="horon-topbar-center" ref={searchRef}>
            <form
              className="horon-search-form"
              onSubmit={(e) => {
                e.preventDefault();
                void runRecall(false);
              }}
            >
              <div className="horon-search-box">
                <Search size={14} className="horon-search-ico" />
                <input
                  ref={inputRef}
                  className="horon-search-input"
                  value={query}
                  onFocus={() => setDropdownOpen(true)}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setDropdownOpen(true);
                  }}
                  placeholder="搜索概念或输入科研情境…"
                  aria-label="搜索概念或 SAG2-JEV 召回"
                />
                {query ? (
                  <button
                    type="button"
                    className="horon-search-clear"
                    title="清空"
                    onClick={() => {
                      setQuery("");
                      setRecallRes(null);
                      setRecallOnly(false);
                      setRecallErr("");
                    }}
                  >
                    <X size={13} />
                  </button>
                ) : (
                  <kbd className="horon-search-kbd">/</kbd>
                )}
              </div>

              <Button size="sm" type="submit" disabled={recalling}>
                <Zap size={12} />
                <span>{recalling ? "召回中…" : "SAG2-JEV 召回"}</span>
              </Button>
              <Button
                size="sm"
                variant="outline"
                type="button"
                disabled={recalling}
                onClick={() => void runRecall(true)}
              >
                BM25
              </Button>

              {dropdownOpen && (
                <div className="horon-dropdown">
                  {query.trim() ? (
                    <>
                      <div className="horon-dropdown-head">
                        <span>概念即时匹配 ({localMatches.length})</span>
                        <span>按 Enter 发起 SAG2-JEV 召回</span>
                      </div>
                      {localMatches.length === 0 ? (
                        <button
                          type="button"
                          className="horon-dropdown-item"
                          onClick={() => void runRecall(false)}
                        >
                          <span className="horon-dropdown-name">
                            用 SAG2-JEV 召回「{query.trim()}」
                          </span>
                          <span className="horon-dropdown-sub">
                            调用 {jev?.model || "JEV"} 进行双跳联想检索并点亮相关概念
                          </span>
                        </button>
                      ) : (
                        localMatches.map((m) => (
                          <button
                            key={m.id}
                            type="button"
                            className="horon-dropdown-item"
                            onClick={() => enterDissection(m.id)}
                          >
                            <div className="horon-dropdown-row">
                              <span className="horon-dropdown-name mono">{m.name}</span>
                              <span className="horon-dropdown-tag">{m.field}</span>
                            </div>
                            <span className="horon-dropdown-sub">{m.snippet}</span>
                          </button>
                        ))
                      )}
                    </>
                  ) : (
                    <>
                      <div className="horon-dropdown-head">
                        <span>快速情境召回示例</span>
                        <span>点击即点亮图谱</span>
                      </div>
                      {QUICK_QUERIES.map((q) => (
                        <button
                          key={q}
                          type="button"
                          className="horon-dropdown-item"
                          onClick={() => void runRecall(false, q)}
                        >
                          <span className="horon-dropdown-name">{q}</span>
                        </button>
                      ))}
                    </>
                  )}
                </div>
              )}
            </form>
          </div>

          <div className="horon-topbar-right">
            <span style={{ fontSize: 12, color: "var(--muted-foreground)" }}>
              <strong style={{ color: "var(--foreground)" }}>{concepts.length}</strong> 概念 ·{" "}
              <strong style={{ color: "var(--foreground)" }}>{mem?.transitions?.length ?? 0}</strong> 共读边
            </span>
          </div>
        </header>

        {/* Compact Scope, Role & LOD Density Filter Bar (Galaxy mode only) */}
        {mode === "galaxy" && (
          <div className="horon-filterbar">
            <div className="horon-filter-group" role="group" aria-label="角色筛选">
              {ROLE_FILTERS.map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`horon-filter-pill ${roleFilter === key ? "is-active" : ""}`}
                  onClick={() => setRoleFilter(key)}
                >
                  {label}
                </button>
              ))}

              <span className="horon-filter-sep" aria-hidden="true" />

              <select
                className="horon-filter-select"
                aria-label="靶点作用域"
                value={targetFilter}
                onChange={(e) => {
                  setTargetFilter(e.target.value);
                  setActiveClusterKey(null);
                }}
              >
                <option value="ALL">全部作用域</option>
                <option value="GLOBAL">通用跨靶点</option>
                {targetOptions.map((t) => (
                  <option key={t} value={t}>
                    靶点 {t}
                  </option>
                ))}
              </select>
            </div>

            <div className="horon-filter-group">
              <span className="horon-tier-badge">{activeTierLabel}</span>
              <span className="horon-filter-sep" aria-hidden="true" />
              <button
                type="button"
                className={`horon-filter-pill ${densityMode === "auto" ? "is-active" : ""}`}
                title="<=48 自动平铺，>48 自动按主题/靶点簇聚合"
                onClick={() => {
                  setDensityMode("auto");
                  setActiveClusterKey(null);
                }}
              >
                自动分层
              </button>
              <button
                type="button"
                className={`horon-filter-pill ${densityMode === "flat" ? "is-active" : ""}`}
                onClick={() => {
                  setDensityMode("flat");
                  setActiveClusterKey(null);
                }}
              >
                平铺
              </button>
              <button
                type="button"
                className={`horon-filter-pill ${densityMode === "cluster" ? "is-active" : ""}`}
                onClick={() => {
                  setDensityMode("cluster");
                  setActiveClusterKey(null);
                  setRecallOnly(false);
                }}
              >
                <Layers size={12} />
                按簇聚合
              </button>
            </div>
          </div>
        )}

        {/* Quiet Single-Line Recall Result Strip with 1-click Recall Subgraph Isolation */}
        {recallErr && <div className="horon-recall-strip is-err">{recallErr}</div>}
        {recallRes && !recallErr && (
          <div className="horon-recall-strip">
            <strong style={{ color: "var(--foreground)" }}>引擎: {recallRes.engine}</strong>
            <span>·</span>
            <span>
              {recallRes.hops} Hop · 点亮 {litRecallCount} 个概念
            </span>
            <button
              type="button"
              className={`horon-recall-toggle ${recallOnly ? "is-on" : ""}`}
              onClick={() => {
                setRecallOnly((v) => !v);
                setActiveClusterKey(null);
              }}
            >
              {recallOnly ? "✓ 仅看召回子图" : "仅看召回子图"}
            </button>
            {(recallHits ?? []).slice(0, 3).map((h) => (
              <button
                key={h.id}
                type="button"
                className={`horon-recall-hit-btn ${inspectedId === h.id ? "active" : ""}`}
                onClick={() => handleNavigate(h.id)}
              >
                <span>{h.name}</span>
                <b>{h.score.toFixed(2)}</b>
              </button>
            ))}
            <button
              type="button"
              className="horon-recall-hit-btn"
              onClick={() => {
                setRecallRes(null);
                setRecallOnly(false);
                setQuery("");
                setInspectorOpen(false);
                setInspectedId(null);
              }}
            >
              清除点亮
            </button>
          </div>
        )}

        {/* Main Unified Interactive Graph Workspace */}
        <div className="horon-workspace">
          {mode === "galaxy" && useClusterView && clusterGraph && (
            <ClusterGraphView
              graph={clusterGraph}
              totalNodes={filteredGraph.nodes.length}
              inspectorOpen={inspectorOpen}
              inspectorWidth={inspectorWidth}
              onDrillCluster={(key) => {
                setActiveClusterKey(key);
                setInspectorOpen(false);
              }}
            />
          )}

          {mode === "galaxy" && !useClusterView && (
            <GalaxyView
              data={filteredGraph}
              selectedId={inspectedId}
              hasRecall={Boolean(recallRes)}
              inspectorOpen={inspectorOpen}
              inspectorWidth={inspectorWidth}
              activeClusterLabel={activeClusterLabel}
              onExitCluster={() => setActiveClusterKey(null)}
              onClearSelection={() => {
                setInspectorOpen(false);
                setInspectedId(null);
              }}
              onNodeClick={openInspector}
              onNodeDoubleClick={enterDissection}
            />
          )}

          {mode === "dissection" && neighborhood && (
            <DissectionView
              data={neighborhood}
              onNavigate={enterDissection}
              onInspect={openInspector}
              onBack={() => setMode("galaxy")}
              rightInset={inspectorOpen ? inspectorWidth : 0}
            />
          )}

          {mode === "audit" && (
            <div className="horon-audit-scroll">
              <div className="horon-audit-card">
                <div className="horon-audit-head">
                  <h3>全部概念清单 ({concepts.length})</h3>
                  <span>点击任意行进入邻域聚焦并展开详情</span>
                </div>
                <div className="horon-audit-table-wrap">
                  <table className="horon-audit-table">
                    <thead>
                      <tr>
                        <th>概念名称</th>
                        <th>角色</th>
                        <th>类别</th>
                        <th>触发书腰 (when_to_read)</th>
                        <th className="is-num">读取 / 增益 / 拦截</th>
                      </tr>
                    </thead>
                    <tbody>
                      {concepts.map((c) => (
                        <tr
                          key={c.id}
                          className="is-clickable"
                          onClick={() => enterDissection(c.id)}
                        >
                          <td className="horon-audit-name">{c.name}</td>
                          <td className="is-nowrap">
                            <Tag status={c.role} />
                          </td>
                          <td className="is-nowrap">{KIND_LABEL[c.kind] ?? c.kind}</td>
                          <td>{c.when_to_read}</td>
                          <td className="mono is-num">
                            {c.hit_count} / {c.help_count} / {c.block_count}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="horon-audit-card">
                <div className="horon-audit-head">
                  <h3>Hook 守卫审计日志</h3>
                  <span>记录每次前置拦截、放行与传感器触发轨迹</span>
                </div>
                {!mem?.recent_hook_events?.length ? (
                  <div className="horon-audit-empty">尚无守卫触发记录（洁净初始基线）</div>
                ) : (
                  <div className="horon-audit-table-wrap">
                    <table className="horon-audit-table">
                      <thead>
                        <tr>
                          <th>动作</th>
                          <th>工具 / 概念</th>
                          <th>详情</th>
                          <th className="is-num">时间</th>
                        </tr>
                      </thead>
                      <tbody>
                        {mem.recent_hook_events.map((ev) => (
                          <tr key={ev.id}>
                            <td className="is-nowrap">
                              <Tag status={ev.decision} />
                            </td>
                            <td className="horon-audit-name">
                              {ev.tool || ev.concept_name || ev.event_type}
                            </td>
                            <td>{ev.detail}</td>
                            <td className="mono is-num">{fmtTime(ev.created_at)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {mode !== "audit" && (
            <InspectorSidebar
              concept={inspectedConcept}
              open={inspectorOpen && Boolean(inspectedConcept)}
              showFocusButton={mode === "galaxy"}
              onFocusDissection={enterDissection}
              onClose={() => {
                setInspectorOpen(false);
                setInspectedId(null);
              }}
              onNavigate={handleNavigate}
              onWidthChange={setInspectorWidth}
            />
          )}
        </div>
      </div>
    </div>
  );
}

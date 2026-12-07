import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { MotionConfig } from "motion/react";
import {
  Activity,
  ArrowUpRight,
  BookOpen,
  BrainCircuit,
  Cpu,
  FlaskConical,
  Moon,
  PanelLeft,
  RefreshCw,
  Search,
  Settings,
  Sun,
  Workflow,
  X,
} from "lucide-react";
import {
  AnimatedSidebar,
  AnimatedSidebarContent,
  AnimatedSidebarFooter,
  AnimatedSidebarHeader,
  AnimatedSidebarInset,
  AnimatedSidebarMenu,
  AnimatedSidebarMenuButton,
  AnimatedSidebarMenuItem,
  AnimatedSidebarProvider,
  AnimatedSidebarTrigger,
} from "@/components/motion/animated-sidebar";
import { LocaleProvider } from "@/lib/i18n";
import { Button, IconButton, Modal, SearchField, Segments, Tag, ToastProvider, useToast } from "./ui";
import {
  useApiResource,
  useGlobalFreshness,
  type FlywheelOverview,
  type MemoryOverview,
  type TimeWindow,
  type WikiTreeResponse,
} from "./api";
import { OverviewView } from "./OverviewView";
import { CandidatesView } from "./CandidatesView";
import { MemoryView } from "./MemoryView";
import { RsiComputeView } from "./RsiComputeView";
import { WikiView } from "./WikiView";
import { SettingsModal } from "./SettingsModal";
import "./style.css";

const NAV_ITEMS = [
  ["workbench", "工作台", Workflow],
  ["target", "研究靶点", FlaskConical],
  ["memory", "Horon 记忆与审阅", BrainCircuit],
  ["wiki", "科研知识库", BookOpen],
  ["cluster", "RSI 与算力集群", Cpu],
] as const;

type ViewId = (typeof NAV_ITEMS)[number][0];

interface ParsedHashRoute {
  view: ViewId;
  target: string;
  seqKey?: string;
  wikiPath?: string | null;
  timeWindow: TimeWindow;
}

const VALID_VIEWS = new Set<string>(NAV_ITEMS.map(([k]) => k));
const VALID_WINDOWS = new Set<string>(["6h", "24h", "72h", "all"]);

function parseHashRoute(): ParsedHashRoute {
  const fallback: ParsedHashRoute = { view: "workbench", target: "EGFR", timeWindow: "24h" };
  if (typeof window === "undefined") return fallback;
  const raw = window.location.hash.replace(/^#\/?/, "");
  if (!raw) return fallback;
  const [pathPart, queryPart] = raw.split("?");
  const segs = pathPart.split("/").filter(Boolean);
  const qs = new URLSearchParams(queryPart || "");
  const wParam = (qs.get("w") || "24h").toLowerCase();
  const timeWindow: TimeWindow = VALID_WINDOWS.has(wParam) ? (wParam as TimeWindow) : "24h";
  const view: ViewId = VALID_VIEWS.has(segs[0]) ? (segs[0] as ViewId) : "workbench";
  const target = view === "target" && segs[1] ? decodeURIComponent(segs[1]).toUpperCase() : "EGFR";
  const seqKey = view === "target" && segs[2] === "seq" && segs[3] ? decodeURIComponent(segs[3]) : undefined;
  const wikiPath = view === "wiki" && qs.get("path") ? qs.get("path") : null;
  return { view, target, seqKey, wikiPath, timeWindow };
}

function buildHashRoute(r: ParsedHashRoute): string {
  const qs = new URLSearchParams();
  if (r.timeWindow !== "24h") qs.set("w", r.timeWindow);
  let path = `#/${r.view}`;
  if (r.view === "target") {
    path += `/${encodeURIComponent(r.target)}`;
    if (r.seqKey) path += `/seq/${encodeURIComponent(r.seqKey)}`;
  } else if (r.view === "wiki" && r.wikiPath) {
    qs.set("path", r.wikiPath);
  }
  const qStr = qs.toString();
  return qStr ? `${path}?${qStr}` : path;
}

const LOCALE_MESSAGES = {
  animatedSidebar: { label: "主导航", toggle: "展开或收起导航", close: "关闭导航" },
  combobox: { empty: "没有匹配结果", search: "搜索…" },
  drawer: { close: "关闭" },
  morphingModal: { close: "关闭窗口" },
  animatedToastStack: { dismiss: "关闭通知" },
};

function StudioShell() {
  const toast = useToast();
  const initRoute = useMemo(parseHashRoute, []);
  const [view, setView] = useState<ViewId>(initRoute.view);
  const [selectedTarget, setSelectedTarget] = useState(initRoute.target);
  const [selectedCandidate, setSelectedCandidate] = useState<string | undefined>(initRoute.seqKey);
  const [focusConceptId, setFocusConceptId] = useState<number | null>(null);
  const [wikiPath, setWikiPath] = useState<string | null>(initRoute.wikiPath ?? null);
  const [timeWindow, setTimeWindow] = useState<TimeWindow>(initRoute.timeWindow);
  const [epoch, setEpoch] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchCursor, setSearchCursor] = useState(0);
  const [sidebar, setSidebar] = useState(() => (typeof window !== "undefined" ? window.innerWidth >= 1024 : true));
  const [mobile, setMobile] = useState(false);
  const contentRef = useRef<HTMLDivElement>(null);
  const freshness = useGlobalFreshness();

  // Sync route state -> URL hash
  useEffect(() => {
    if (typeof window === "undefined") return;
    const nextHash = buildHashRoute({
      view,
      target: selectedTarget,
      seqKey: selectedCandidate,
      wikiPath,
      timeWindow,
    });
    if (window.location.hash !== nextHash) {
      window.history.replaceState(null, "", nextHash);
    }
  }, [view, selectedTarget, selectedCandidate, wikiPath, timeWindow]);

  // Listen to browser Back/Forward hashchange
  useEffect(() => {
    const onHash = () => {
      const r = parseHashRoute();
      setView(r.view);
      setSelectedTarget(r.target);
      setSelectedCandidate(r.seqKey);
      if (r.wikiPath !== undefined) setWikiPath(r.wikiPath);
      setTimeWindow(r.timeWindow);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const [dark, setDark] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem("studio-theme");
      return saved ? saved === "dark" : true;
    } catch {
      return true;
    }
  });

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("studio-theme", dark ? "dark" : "light");
    } catch {
      // ignore storage errors
    }
  }, [dark]);

  useEffect(() => {
    const mq = window.matchMedia("(min-width: 1024px)");
    const update = () => setSidebar(mq.matches);
    mq.addEventListener("change", update);
    return () => mq.removeEventListener("change", update);
  }, []);

  const { data: overview, loading: ovLoading, error: ovError, refresh } = useApiResource<FlywheelOverview>(
    "/api/flywheel/overview",
    12000,
    epoch,
  );
  const { data: memData } = useApiResource<MemoryOverview>(
    searchOpen ? "/api/memory/overview" : null,
    0,
    epoch,
  );
  const { data: wikiTreeData } = useApiResource<WikiTreeResponse>(
    searchOpen ? "/api/wiki/tree" : null,
    0,
    epoch,
  );

  const manualRefresh = useCallback(() => {
    setRefreshing(true);
    setEpoch((n) => n + 1);
    refresh();
    toast("状态已同步");
    window.setTimeout(() => setRefreshing(false), 600);
  }, [refresh, toast]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen((v) => !v);
        return;
      }
      if ((e.target as HTMLElement)?.closest('input,textarea,[contenteditable],[role="dialog"]')) return;
      if (e.key === "/") {
        e.preventDefault();
        setSearchOpen(true);
      } else if (e.key.toLowerCase() === "r" && !e.metaKey && !e.ctrlKey) {
        e.preventDefault();
        manualRefresh();
      } else if (["1", "2", "3", "4", "5"].includes(e.key)) {
        const entry = NAV_ITEMS[Number(e.key) - 1];
        if (entry) setView(entry[0]);
      } else if (e.key === "Escape") {
        setSearchOpen(false);
        setMobile(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [manualRefresh]);

  const handleSelectTarget = (targetId: string, candidateId?: string) => {
    setSelectedTarget(targetId);
    setSelectedCandidate(candidateId);
    setView("target");
    if (contentRef.current) contentRef.current.scrollTop = 0;
  };

  const handleOpenWiki = (path?: string) => {
    if (path) setWikiPath(path);
    setView("wiki");
    if (contentRef.current) contentRef.current.scrollTop = 0;
  };

  const activeTitle = NAV_ITEMS.find(([k]) => k === view)?.[1] || "工作台";

  const quickHits = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const tHits = (overview?.targets || [])
      .filter((t) => !q || t.target_id.toLowerCase().includes(q) || t.molecule_type.toLowerCase().includes(q))
      .map((t) => ({
        kind: "靶点",
        id: t.target_id,
        title: `${t.target_id} (${t.molecule_type})`,
        sub: `${t.unique_sequences ?? t.candidates} 唯一序列 · 校准 ${t.calibrated_vram_gb ?? "—"}G · ${t.ctrl_ratio ? `${t.ctrl_ratio.toFixed(2)}× Ctrl` : "基线中"}`,
        onPick: () => {
          setSearchOpen(false);
          handleSelectTarget(t.target_id);
        },
      }));
    const mHits = (memData?.concepts || [])
      .filter((c) => !q || c.name.toLowerCase().includes(q) || c.when_to_read.toLowerCase().includes(q))
      .slice(0, 6)
      .map((c) => ({
        kind: c.role === "guard" ? "Guard" : c.role === "sensor" ? "Sensor" : "记忆",
        id: `mem-${c.id}`,
        title: c.name,
        sub: c.when_to_read,
        onPick: () => {
          setSearchOpen(false);
          setFocusConceptId(c.id);
          setView("memory");
        },
      }));
    const wHits = (wikiTreeData?.notes || [])
      .filter(
        (n) =>
          q &&
          (n.path.toLowerCase().includes(q) ||
            (n.title || "").toLowerCase().includes(q) ||
            n.tags.some((t) => t.toLowerCase().includes(q))),
      )
      .slice(0, 5)
      .map((n) => ({
        kind: "Wiki",
        id: `wiki-${n.path}`,
        title: n.title || n.path,
        sub: n.path,
        onPick: () => {
          setSearchOpen(false);
          handleOpenWiki(n.path);
        },
      }));
    return [...tHits, ...mHits, ...wHits];
  }, [overview, memData, wikiTreeData, searchQuery]);

  useEffect(() => {
    setSearchCursor(0);
  }, [searchQuery, searchOpen]);

  return (
    <AnimatedSidebarProvider
      open={sidebar}
      onOpenChange={setSidebar}
      openMobile={mobile}
      onOpenMobileChange={setMobile}
      style={{
        "--sidebar-width": "240px",
        "--sidebar-width-icon": "64px",
        "--sidebar-width-mobile": "260px",
      }}
      className="studio-shell"
    >
      <AnimatedSidebar
        className="studio-sidebar"
        panelClassName="studio-sidebar-panel"
        ariaLabel="工作区导航"
      >
        <AnimatedSidebarHeader>
          <a
            className="brand"
            href="#workbench"
            onClick={(e) => {
              e.preventDefault();
              setView("workbench");
            }}
          >
            <img src="/logos/fold-a.svg" alt="Protein Studio" />
            <span>
              Protein<span className="brand-light">Studio</span>
            </span>
          </a>
        </AnimatedSidebarHeader>
        <AnimatedSidebarContent>
          <div className="sidebar-caption">自主研究工作台</div>
          <AnimatedSidebarMenu>
            {NAV_ITEMS.map(([key, label, Icon]) => (
              <AnimatedSidebarMenuItem key={key}>
                <AnimatedSidebarMenuButton
                  isActive={view === key}
                  icon={<Icon size={18} />}
                  onSelect={() => {
                    setView(key);
                    if (contentRef.current) contentRef.current.scrollTop = 0;
                  }}
                >
                  {label}
                </AnimatedSidebarMenuButton>
              </AnimatedSidebarMenuItem>
            ))}
          </AnimatedSidebarMenu>
        </AnimatedSidebarContent>
        <AnimatedSidebarFooter>
          <div className="preview-indicator">
            <i className={ovError ? "" : "writable"} />
            <div>
              <strong>Pi-Native · vNext</strong>
              <small>{ovError ? "本地接口重连中" : "MCP 控制面 · 实时看板"}</small>
            </div>
          </div>
        </AnimatedSidebarFooter>
      </AnimatedSidebar>

      <AnimatedSidebarInset className="studio-inset">
        <header className="topbar">
          <div className="breadcrumb">
            <AnimatedSidebarTrigger>
              <PanelLeft size={18} />
            </AnimatedSidebarTrigger>
            <span className="ws-trigger-name" style={{ fontWeight: 600 }}>
              {overview?.workspace_name || "protein_design"}
            </span>
            <span className="ws-mode-chip is-preset">{overview?.targets?.length || 7} 赛道基线</span>
            <span>/</span>
            <strong>{activeTitle}</strong>
            {view === "target" && selectedTarget && (
              <span className="scope-pill" title="当前聚焦靶点">
                <span>靶点 {selectedTarget}</span>
                <button
                  type="button"
                  aria-label="返回总览"
                  onClick={() => setView("workbench")}
                >
                  <X size={12} />
                </button>
              </span>
            )}
          </div>

          <Button
            variant="ghost"
            className="global-search"
            aria-label="搜索研究空间"
            onClick={() => setSearchOpen(true)}
          >
            <Search size={16} />
            <span>搜索靶点、记忆…</span>
            <kbd>⌘K</kbd>
          </Button>

          <div className="actions">
            <div className="fw-window-group" role="tablist" aria-label="全局时间窗口">
              {(
                [
                  ["6h", "6h"],
                  ["24h", "24h"],
                  ["72h", "72h"],
                  ["all", "全部"],
                ] as const
              ).map(([w, lbl]) => (
                <button
                  key={w}
                  type="button"
                  role="tab"
                  aria-selected={timeWindow === w}
                  className={"fw-window-pill" + (timeWindow === w ? " is-active" : "")}
                  onClick={() => setTimeWindow(w)}
                >
                  {lbl}
                </button>
              ))}
            </div>
            {overview && (
              <span
                className="topbar-seg-item"
                style={{ fontSize: 12, color: "var(--muted-foreground)" }}
                title={
                  freshness.ageSec != null
                    ? `最近同步于 ${freshness.ageSec}s 前`
                    : "正在同步"
                }
              >
                <Activity size={13} />
                <span className="mono">
                  {overview.counts.unique_sequences ?? overview.counts.candidates} 序列 ·{" "}
                  {overview.counts.predictions} 评 · {overview.memory.active}/{overview.memory.total} 概念
                  {freshness.ageSec != null ? ` · ${freshness.ageSec}s前` : ""}
                </span>
              </span>
            )}
            <a
              className="mode-popout-btn"
              href="/lite"
              title="打开零依赖 /lite 简版"
              aria-label="打开零依赖 /lite 简版"
            >
              <ArrowUpRight size={14} />
            </a>
            <IconButton label="运行参数设置" onClick={() => setSettingsOpen(true)}>
              <Settings size={16} />
            </IconButton>
            <IconButton label="刷新状态 (R)" disabled={refreshing} onClick={manualRefresh}>
              <RefreshCw size={16} className={refreshing ? "refresh-spinning" : ""} />
            </IconButton>
            <IconButton label={dark ? "切换浅色主题" : "切换深色主题"} onClick={() => setDark((d) => !d)}>
              {dark ? <Sun size={17} /> : <Moon size={17} />}
            </IconButton>
          </div>
        </header>

        <div className="main-scroll" ref={contentRef}>
          <main className="page-container">
            {(ovError || freshness.staleError) && (
              <div className="connection-note">
                <Tag color="amber">{ovError ? "仪表盘连接异常" : "数据可能过期 (STALE)"}</Tag>
                <span>{ovError || freshness.staleError}</span>
              </div>
            )}

            {view === "workbench" && (
              <OverviewView
                overview={overview}
                loading={ovLoading}
                epoch={epoch}
                timeWindow={timeWindow}
                onSelectTarget={handleSelectTarget}
                onOpenMemory={() => setView("memory")}
                onOpenCluster={() => setView("cluster")}
              />
            )}
            {view === "target" && (
              <CandidatesView
                targets={overview?.targets || []}
                selectedTarget={selectedTarget}
                onChangeTarget={(tid) => {
                  setSelectedTarget(tid);
                  setSelectedCandidate(undefined);
                }}
                initialCandidateId={selectedCandidate}
                onSelectSequenceKey={setSelectedCandidate}
                timeWindow={timeWindow}
                dark={dark}
                epoch={epoch}
              />
            )}
            {view === "memory" && (
              <MemoryView
                dark={dark}
                epoch={epoch}
                initialFocusConceptId={focusConceptId}
                onOpenWiki={handleOpenWiki}
              />
            )}
            {view === "wiki" && (
              <WikiView
                epoch={epoch}
                initialPath={wikiPath}
                onOpenMemory={() => setView("memory")}
              />
            )}
            {view === "cluster" && (
              <RsiComputeView
                epoch={epoch}
                timeWindow={timeWindow}
                onOpenWiki={handleOpenWiki}
                onOpenMemory={() => setView("memory")}
              />
            )}
          </main>
        </div>

        <Modal open={searchOpen} onClose={() => setSearchOpen(false)} title="快速跳转（⌘K / ↑↓ 选定 / Enter 跳转）">
          <div
            style={{ display: "flex", flexDirection: "column", gap: 12 }}
            onKeyDown={(e) => {
              if (!quickHits.length) return;
              if (e.key === "ArrowDown") {
                e.preventDefault();
                setSearchCursor((c) => (c + 1) % quickHits.length);
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setSearchCursor((c) => (c - 1 + quickHits.length) % quickHits.length);
              } else if (e.key === "Enter") {
                e.preventDefault();
                quickHits[searchCursor]?.onPick();
              }
            }}
          >
            <SearchField
              value={searchQuery}
              onChange={setSearchQuery}
              placeholder="输入靶点名（如 EGFR）、Horon 概念名或 Wiki 标题…"
            />
            <div style={{ maxHeight: 340, overflowY: "auto", display: "flex", flexDirection: "column", gap: 6 }}>
              {quickHits.map((item, idx) => (
                <Button
                  key={item.id}
                  variant="ghost"
                  className={"list-action-row" + (idx === searchCursor ? " is-active" : "")}
                  onMouseEnter={() => setSearchCursor(idx)}
                  onClick={item.onPick}
                >
                  <span>
                    <strong>{item.title}</strong>
                    <small>{item.sub}</small>
                  </span>
                  <Tag
                    status={item.kind === "Guard" ? "guard" : item.kind === "Sensor" ? "sensor" : undefined}
                    color={
                      item.kind === "Guard"
                        ? "amber"
                        : item.kind === "靶点"
                          ? "blue"
                          : item.kind === "Wiki"
                            ? "green"
                            : "neutral"
                    }
                  >
                    {item.kind}
                  </Tag>
                </Button>
              ))}
            </div>
          </div>
        </Modal>

        <SettingsModal
          open={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          onSaved={() => {
            setEpoch((n) => n + 1);
            refresh();
            toast("运行参数已保存至 configs/local/settings.yaml");
          }}
        />
      </AnimatedSidebarInset>
    </AnimatedSidebarProvider>
  );
}

export function StudioApp() {
  return (
    <MotionConfig reducedMotion="user">
      <LocaleProvider locale="zh-CN" messages={LOCALE_MESSAGES}>
        <ToastProvider>
          <StudioShell />
        </ToastProvider>
      </LocaleProvider>
    </MotionConfig>
  );
}

const rootEl = typeof document !== "undefined" ? document.getElementById("root") : null;
if (rootEl) {
  createRoot(rootEl).render(
    <React.StrictMode>
      <StudioApp />
    </React.StrictMode>,
  );
}

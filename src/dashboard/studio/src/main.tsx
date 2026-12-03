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
import { Button, IconButton, Modal, SearchField, Tag, ToastProvider, useToast } from "./ui";
import { useApiResource, type FlywheelOverview, type MemoryOverview } from "./api";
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

const LOCALE_MESSAGES = {
  animatedSidebar: { label: "主导航", toggle: "展开或收起导航", close: "关闭导航" },
  combobox: { empty: "没有匹配结果", search: "搜索…" },
  drawer: { close: "关闭" },
  morphingModal: { close: "关闭窗口" },
  animatedToastStack: { dismiss: "关闭通知" },
};

function StudioShell() {
  const toast = useToast();
  const [view, setView] = useState<ViewId>("workbench");
  const [selectedTarget, setSelectedTarget] = useState("EGFR");
  const [selectedCandidate, setSelectedCandidate] = useState<string | undefined>(undefined);
  const [wikiPath, setWikiPath] = useState<string | null>(null);
  const [epoch, setEpoch] = useState(0);
  const [refreshing, setRefreshing] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [sidebar, setSidebar] = useState(() => (typeof window !== "undefined" ? window.innerWidth >= 1024 : true));
  const [mobile, setMobile] = useState(false);
  const contentRef = useRef<HTMLDivElement>(null);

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
        sub: `${t.candidates} 候选 · 校准 ${t.calibrated_vram_gb ?? "—"}G · ${t.ctrl_ratio ? `${t.ctrl_ratio.toFixed(2)}× Ctrl` : "基线中"}`,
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
          setView("memory");
        },
      }));
    return [...tHits, ...mHits];
  }, [overview, memData, searchQuery]);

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
              changjiang_2026
            </span>
            <span className="ws-mode-chip is-preset">7 赛道基线</span>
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
            {overview && (
              <span className="topbar-seg-item" style={{ fontSize: 12, color: "var(--muted-foreground)" }}>
                <Activity size={13} />
                <span className="mono">
                  {overview.counts.candidates} 候选 · {overview.counts.predictions} 评价 · {overview.memory.active} 概念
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
            {ovError && (
              <div className="connection-note">
                <Tag color="amber">仪表盘连接异常</Tag>
                <span>{ovError}</span>
              </div>
            )}

            {view === "workbench" && (
              <OverviewView
                overview={overview}
                loading={ovLoading}
                epoch={epoch}
                onSelectTarget={handleSelectTarget}
                onOpenMemory={() => setView("memory")}
                onOpenCluster={() => setView("cluster")}
              />
            )}
            {view === "target" && (
              <CandidatesView
                targets={overview?.targets || []}
                selectedTarget={selectedTarget}
                onChangeTarget={setSelectedTarget}
                initialCandidateId={selectedCandidate}
                dark={dark}
                epoch={epoch}
              />
            )}
            {view === "memory" && <MemoryView dark={dark} epoch={epoch} onOpenWiki={handleOpenWiki} />}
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
                onOpenWiki={handleOpenWiki}
                onOpenMemory={() => setView("memory")}
              />
            )}
          </main>
        </div>

        <Modal open={searchOpen} onClose={() => setSearchOpen(false)} title="快速跳转（⌘K / /）">
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <SearchField
              value={searchQuery}
              onChange={setSearchQuery}
              placeholder="输入靶点名（如 EGFR、TFR1）或 Horon 概念名…"
            />
            <div style={{ maxHeight: 340, overflowY: "auto", display: "flex", flexDirection: "column", gap: 6 }}>
              {quickHits.map((item) => (
                <Button
                  key={item.id}
                  variant="ghost"
                  className="list-action-row"
                  onClick={item.onPick}
                >
                  <span>
                    <strong>{item.title}</strong>
                    <small>{item.sub}</small>
                  </span>
                  <Tag
                    status={item.kind === "Guard" ? "guard" : item.kind === "Sensor" ? "sensor" : undefined}
                    color={item.kind === "Guard" ? "amber" : item.kind === "靶点" ? "blue" : "neutral"}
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

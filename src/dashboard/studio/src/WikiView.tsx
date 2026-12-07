import { isValidElement, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import ReactMarkdown, { defaultUrlTransform } from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowLeftRight,
  BookOpen,
  ChevronDown,
  ChevronRight,
  FilePlus2,
  FileText,
  Folder,
  FolderOpen,
  Link2,
  ListTree,
  Search,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { Button, Empty, Modal, Panel, Tag, useToast } from "./ui";
import {
  fetchJson,
  postJson,
  useApiResource,
  type WikiNoteResponse,
  type WikiSearchResult,
  type WikiTreeNote,
  type WikiTreeResponse,
} from "./api";

const WIKI_QUICK_QUERIES = [
  "TFR1 爆显存怎么处理以及遇到 NO_CONTACT 该换什么模型",
  "什么时候切 BindCraft2 或 PPIFlow 替代 RFD4",
  "0.008 噪声带与 5-seed 晋级判据",
  "VHH 局部 CDR 精修适用条件与早停规则",
];

const FOLDER_LABELS: Record<string, string> = {
  "01_targets": "01 · 靶点科研档案",
  "02_literature": "02 · 文献与前沿调研",
  "03_experiments": "03 · 实验分析与复盘",
  "04_models_and_recipes": "04 · 模型画像与配方",
  "05_rsi_proposals": "05 · RSI 进化提案",
  _templates: "_templates · 笔记模板",
};

export interface TocHeading {
  id: string;
  level: number;
  text: string;
}

interface FolderTreeNode {
  kind: "folder";
  name: string;
  path: string;
  label: string;
  children: VaultTreeNode[];
  noteCount: number;
}

interface FileTreeNode {
  kind: "file";
  name: string;
  path: string;
  note: WikiTreeNote;
}

type VaultTreeNode = FolderTreeNode | FileTreeNode;

function stripFrontmatter(raw: string): string {
  return raw.replace(/^---\s*\r?\n[\s\S]*?\r?\n---\s*(?:\r?\n)?/, "");
}

function slugifyHeading(text: string): string {
  const clean = text
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s-]/gu, "")
    .replace(/\s+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
  return clean || "section";
}

function makeHeadingIdAllocator() {
  const counts = new Map<string, number>();
  return (text: string): string => {
    const base = slugifyHeading(text);
    const n = counts.get(base) ?? 0;
    counts.set(base, n + 1);
    return n === 0 ? `wiki-h-${base}` : `wiki-h-${base}-${n}`;
  };
}

function plainTextFromNode(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(plainTextFromNode).join("");
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return plainTextFromNode(node.props.children);
  }
  return "";
}

/**
 * Converts Obsidian [[target|label]] and table-escaped [[target\|label]] into
 * standard Markdown links with a `wikilink:` URI scheme while skipping fenced
 * code blocks and inline code spans.
 */
export function preprocessObsidianWikilinks(rawMarkdown: string): string {
  const body = stripFrontmatter(rawMarkdown);
  const lines = body.split("\n");
  let inFence = false;
  let fenceChar = "";

  const replaceInline = (line: string): string => {
    // Split around inline code spans (`...`) so code examples remain untouched
    const segments = line.split(/(`[^`]*`)/g);
    return segments
      .map((seg, idx) => {
        if (idx % 2 === 1) return seg;
        return seg.replace(
          /\[\[([^\[\]|#\\]+)(?:#[^\[\]|\\]+)?(?:\\?\|([^\[\]]+))?\]\]/g,
          (_match, rawTarget: string, rawLabel?: string) => {
            const target = rawTarget.trim();
            const fallbackLabel = target.split("/").pop() || target;
            const label = (rawLabel || fallbackLabel).trim().replace(/\]/g, "\\]");
            return `[${label}](wikilink:${encodeURIComponent(target)})`;
          },
        );
      })
      .join("");
  };

  return lines
    .map((line) => {
      const fenceMatch = line.match(/^\s*(```+|~~~+)/);
      if (fenceMatch) {
        const marker = fenceMatch[1][0];
        if (!inFence) {
          inFence = true;
          fenceChar = marker;
        } else if (marker === fenceChar) {
          inFence = false;
          fenceChar = "";
        }
        return line;
      }
      if (inFence) return line;
      return replaceInline(line);
    })
    .join("\n");
}

function stripInlineMd(text: string): string {
  return text
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/~~([^~]+)~~/g, "$1")
    .trim();
}

export function extractTocHeadings(processedMarkdown: string): TocHeading[] {
  const out: TocHeading[] = [];
  const nextId = makeHeadingIdAllocator();
  let inFence = false;

  for (const line of processedMarkdown.split("\n")) {
    if (/^\s*(```+|~~~+)/.test(line)) {
      inFence = !inFence;
      continue;
    }
    if (inFence) continue;
    const m = line.match(/^(#{1,4})\s+(.+?)\s*#*\s*$/);
    if (!m) continue;
    const level = m[1].length;
    const text = stripInlineMd(m[2]);
    if (!text) continue;
    out.push({ id: nextId(text), level, text });
  }
  return out;
}

function buildVaultTree(notes: WikiTreeNote[]): VaultTreeNode[] {
  interface MutableFolder {
    name: string;
    path: string;
    folders: Map<string, MutableFolder>;
    files: FileTreeNode[];
  }

  const root: MutableFolder = { name: "", path: "", folders: new Map(), files: [] };

  for (const note of notes) {
    const parts = note.path.split("/").filter(Boolean);
    if (parts.length === 0) continue;
    let cur = root;
    for (let i = 0; i < parts.length - 1; i++) {
      const seg = parts[i];
      const fPath = parts.slice(0, i + 1).join("/");
      let child = cur.folders.get(seg);
      if (!child) {
        child = { name: seg, path: fPath, folders: new Map(), files: [] };
        cur.folders.set(seg, child);
      }
      cur = child;
    }
    cur.files.push({
      kind: "file",
      name: parts[parts.length - 1],
      path: note.path,
      note,
    });
  }

  const sortFolderRank = (name: string) => {
    if (name.startsWith("_")) return `zzz_${name}`;
    return name;
  };

  const finalize = (folder: MutableFolder): { nodes: VaultTreeNode[]; count: number } => {
    const folderNodes: FolderTreeNode[] = [...folder.folders.values()]
      .sort((a, b) => sortFolderRank(a.name).localeCompare(sortFolderRank(b.name)))
      .map((sub) => {
        const res = finalize(sub);
        return {
          kind: "folder",
          name: sub.name,
          path: sub.path,
          label: FOLDER_LABELS[sub.path] || FOLDER_LABELS[sub.name] || sub.name,
          children: res.nodes,
          noteCount: res.count,
        };
      });

    const fileNodes = [...folder.files].sort((a, b) => {
      if (a.path === "index.md") return -1;
      if (b.path === "index.md") return 1;
      return a.name.localeCompare(b.name);
    });

    const nodes: VaultTreeNode[] = folder.path === ""
      ? [...fileNodes, ...folderNodes]
      : [...folderNodes, ...fileNodes];
    const count =
      fileNodes.length + folderNodes.reduce((sum, f) => sum + f.noteCount, 0);
    return { nodes, count };
  };

  return finalize(root).nodes;
}

function collectAllFolderPaths(nodes: VaultTreeNode[]): string[] {
  const out: string[] = [];
  for (const n of nodes) {
    if (n.kind === "folder") {
      out.push(n.path);
      out.push(...collectAllFolderPaths(n.children));
    }
  }
  return out;
}

function ancestorFolderPaths(filePath: string): string[] {
  const parts = filePath.split("/").filter(Boolean);
  const out: string[] = [];
  for (let i = 1; i < parts.length; i++) {
    out.push(parts.slice(0, i).join("/"));
  }
  return out;
}

function wikiUrlTransform(url: string): string {
  if (url.startsWith("wikilink:")) return url;
  return defaultUrlTransform(url);
}

export function WikiView({
  epoch,
  initialPath,
  onOpenMemory,
}: {
  epoch: number;
  initialPath?: string | null;
  onOpenMemory: () => void;
}) {
  const toast = useToast();
  const [localEpoch, setLocalEpoch] = useState(0);
  const { data: tree, loading: treeLoading } = useApiResource<WikiTreeResponse>(
    "/api/wiki/tree",
    30000,
    epoch + localEpoch,
  );
  const [selectedPath, setSelectedPath] = useState<string>(initialPath || "index.md");
  const [treeFilter, setTreeFilter] = useState("");
  const [collapsedFolders, setCollapsedFolders] = useState<Set<string>>(
    () => new Set(["_templates"]),
  );
  const [activeHeadingId, setActiveHeadingId] = useState<string | null>(null);

  const [query, setQuery] = useState("");
  const [maxHops, setMaxHops] = useState<number>(2);
  const [searching, setSearching] = useState(false);
  const [searchRes, setSearchRes] = useState<WikiSearchResult | null>(null);
  const [searchErr, setSearchErr] = useState("");

  // New/append note modal
  const [composeOpen, setComposeOpen] = useState(false);
  const [newPath, setNewPath] = useState("02_literature/new_survey.md");
  const [newTitle, setNewTitle] = useState("");
  const [newSection, setNewSection] = useState("");
  const [newContent, setNewContent] = useState("");
  const [writeMode, setWriteMode] = useState<"append" | "overwrite">("append");
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);
  const [savingNote, setSavingNote] = useState(false);

  const existingNoteMatch = useMemo(() => {
    const norm = newPath.trim().replace(/^\/+/, "").toLowerCase();
    return (tree?.notes || []).find((n) => n.path.toLowerCase() === norm) || null;
  }, [tree, newPath]);

  useEffect(() => {
    if (initialPath) setSelectedPath(initialPath);
  }, [initialPath]);

  // Auto-expand ancestor folders when opening a note inside a collapsed branch
  useEffect(() => {
    const ancestors = ancestorFolderPaths(selectedPath);
    if (ancestors.length === 0) return;
    setCollapsedFolders((prev) => {
      let changed = false;
      const next = new Set(prev);
      for (const a of ancestors) {
        if (next.delete(a)) changed = true;
      }
      return changed ? next : prev;
    });
    setActiveHeadingId(null);
  }, [selectedPath]);

  const {
    data: noteData,
    loading: noteLoading,
    error: noteError,
    errorStatus: noteErrorStatus,
    errorRetryable: noteErrorRetryable,
    refresh: refreshNote,
  } = useApiResource<WikiNoteResponse>(
    selectedPath ? `/api/wiki/note?path=${encodeURIComponent(selectedPath)}` : null,
    0,
    epoch + localEpoch,
    { revalidateOnMount: true },
  );

  const filteredNotes = useMemo(() => {
    const all = tree?.notes || [];
    const q = treeFilter.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (n) =>
        n.path.toLowerCase().includes(q) ||
        (n.title || "").toLowerCase().includes(q) ||
        n.tags.some((t) => t.toLowerCase().includes(q)) ||
        n.targets.some((t) => t.toLowerCase().includes(q)),
    );
  }, [tree, treeFilter]);

  const vaultTree = useMemo(() => buildVaultTree(filteredNotes), [filteredNotes]);
  const allFolderPaths = useMemo(() => collectAllFolderPaths(vaultTree), [vaultTree]);
  const isAllCollapsed =
    allFolderPaths.length > 0 && allFolderPaths.every((p) => collapsedFolders.has(p));

  const toggleFolder = useCallback((folderPath: string) => {
    setCollapsedFolders((prev) => {
      const next = new Set(prev);
      if (next.has(folderPath)) next.delete(folderPath);
      else next.add(folderPath);
      return next;
    });
  }, []);

  const toggleExpandAll = useCallback(() => {
    if (isAllCollapsed) {
      setCollapsedFolders(new Set());
    } else {
      setCollapsedFolders(new Set(allFolderPaths));
    }
  }, [isAllCollapsed, allFolderPaths]);

  const resolveAndOpen = useCallback(
    (target: string) => {
      const clean = target.trim().replace(/^\/+/, "").replace(/\.md$/i, "");
      const exact = (tree?.notes || []).find(
        (n) => n.path.replace(/\.md$/i, "").toLowerCase() === clean.toLowerCase(),
      );
      if (exact) {
        setSelectedPath(exact.path);
        return;
      }
      const byStem = (tree?.notes || []).find(
        (n) =>
          n.path.split("/").pop()?.replace(/\.md$/i, "").toLowerCase() ===
          clean.split("/").pop()?.toLowerCase(),
      );
      setSelectedPath(byStem ? byStem.path : `${clean}.md`);
    },
    [tree],
  );

  const runSearch = async (q: string, offline: boolean) => {
    const clean = q.trim();
    if (!clean) return;
    setQuery(clean);
    setSearching(true);
    setSearchErr("");
    try {
      const out = await fetchJson<WikiSearchResult>(
        `/api/wiki/search?q=${encodeURIComponent(clean)}&hops=${maxHops}&offline=${offline ? "1" : "0"}`,
      );
      setSearchRes(out);
    } catch (e) {
      setSearchErr(e instanceof Error ? e.message : "SAG2-Wiki 检索失败");
    } finally {
      setSearching(false);
    }
  };

  const handleSaveNote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPath.trim() || !newContent.trim()) return;
    const willAppend = Boolean(newSection.trim()) || (Boolean(existingNoteMatch) && writeMode === "append");
    if (existingNoteMatch && !willAppend && !confirmOverwrite) {
      toast("该笔记已存在，请勾选确认整页覆盖或改选追加模式", true);
      return;
    }
    setSavingNote(true);
    try {
      const res = await postJson<{ ok: boolean; note: WikiNoteResponse["note"] }>("/api/wiki/write", {
        path: newPath.trim(),
        title: newTitle.trim() || undefined,
        section: newSection.trim() || undefined,
        append: willAppend,
        content: newContent,
      });
      setComposeOpen(false);
      setNewContent("");
      setNewSection("");
      setConfirmOverwrite(false);
      setSelectedPath(res.note.path);
      setLocalEpoch((n) => n + 1);
      toast(`已写入并增量索引 ${res.note.path}`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "写入笔记失败", true);
    } finally {
      setSavingNote(false);
    }
  };

  const isNoteNotFound = noteErrorStatus === 404;
  const activeNote = isNoteNotFound ? undefined : noteData?.note;
  const activeLinks = isNoteNotFound ? undefined : noteData?.links;

  const processedMarkdown = useMemo(
    () => (activeNote ? preprocessObsidianWikilinks(activeNote.content) : ""),
    [activeNote],
  );
  const tocHeadings = useMemo(() => extractTocHeadings(processedMarkdown), [processedMarkdown]);

  const scrollToHeading = useCallback((id: string) => {
    setActiveHeadingId(id);
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }, []);

  const renderTreeNodes = (nodes: VaultTreeNode[], depth = 0): ReactNode =>
    nodes.map((node) => {
      if (node.kind === "folder") {
        const isOpen = Boolean(treeFilter.trim()) || !collapsedFolders.has(node.path);
        return (
          <div key={node.path} className="wiki-tree-branch">
            <button
              type="button"
              className="wiki-folder-btn"
              style={{ paddingLeft: 6 + depth * 12 }}
              aria-expanded={isOpen}
              onClick={() => toggleFolder(node.path)}
            >
              <span className="wiki-folder-caret" aria-hidden="true">
                {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              </span>
              {isOpen ? (
                <FolderOpen size={13} className="wiki-folder-ico is-open" />
              ) : (
                <Folder size={13} className="wiki-folder-ico" />
              )}
              <span className="wiki-folder-label">{node.label}</span>
              <span className="wiki-folder-count mono">{node.noteCount}</span>
            </button>
            {isOpen && (
              <div className="wiki-folder-children" style={{ marginLeft: 12 + depth * 12 }}>
                {renderTreeNodes(node.children, depth + 1)}
              </div>
            )}
          </div>
        );
      }

      const n = node.note;
      const active = selectedPath === n.path;
      return (
        <button
          key={n.path}
          type="button"
          className={"wiki-tree-item" + (active ? " is-active" : "")}
          style={{ paddingLeft: depth === 0 ? 10 : 8 }}
          onClick={() => (selectedPath === n.path ? refreshNote() : setSelectedPath(n.path))}
          title={n.path}
        >
          <FileText size={13} className="wiki-file-ico" />
          <span className="wiki-tree-name">{n.title || node.name}</span>
          <small className="mono">{n.line_count}L</small>
        </button>
      );
    });

  // Allocate heading IDs deterministically in sync with extractTocHeadings
  const allocHeadingId = makeHeadingIdAllocator();

  return (
    <div className="fw-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">OBSIDIAN RESEARCH VAULT · EMBEDDING-FREE SAG2-WIKI</div>
          <h1>科研知识库（Obsidian Vault）</h1>
          <p>
            内置 GFM Markdown 引擎 + 递归目录树 + 文档大纲与 <code>[[wikilinks]]</code> 双向图谱 · 零向量库 · BM25 隐式超图 + JEV 多跳检索
          </p>
        </div>
        <div className="actions">
          {tree && (
            <Tag color="blue">
              {tree.stats.files} 笔记 · {tree.stats.passages} 段落 · {tree.stats.links} 双链
            </Tag>
          )}
          <Button variant="outline" size="sm" onClick={() => setComposeOpen(true)}>
            <FilePlus2 size={14} />
            <span>新建 / 追加笔记</span>
          </Button>
          <Button variant="outline" size="sm" onClick={onOpenMemory}>
            <Zap size={14} />
            <span>Horon 记忆图谱</span>
          </Button>
        </div>
      </div>

      {/* SAG2-Wiki Multi-Hop Search Bar */}
      <Panel
        title="SAG2-Wiki 无 Embedding 多跳检索"
        subtitle="Hop 0: SQLite FTS5 BM25 隐式超图 → Hop 1: JEV 语义判别 → Hop 2: Obsidian [[wikilinks]] + 术语激活链式重排"
      >
        <div className="wiki-search-bar">
          <div className="wiki-search-input-wrap">
            <Search size={15} />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void runSearch(query, false);
              }}
              placeholder="输入科研问题（如：TFR1 爆显存怎么处理、何时切 BindCraft2 或 PPIFlow）…"
            />
          </div>
          <select
            className="wiki-hop-select mono"
            value={maxHops}
            onChange={(e) => setMaxHops(Number(e.target.value))}
            aria-label="最大检索跳数"
          >
            <option value={1}>1 Hop</option>
            <option value={2}>2 Hops</option>
            <option value={3}>3 Hops</option>
          </select>
          <Button size="sm" disabled={searching} onClick={() => void runSearch(query, false)}>
            <Sparkles size={14} />
            <span>{searching ? "检索中…" : "SAG2-JEV 检索"}</span>
          </Button>
          <Button variant="outline" size="sm" disabled={searching} onClick={() => void runSearch(query, true)}>
            <span>离线 BM25</span>
          </Button>
        </div>

        <div className="wiki-quick-pills">
          {WIKI_QUICK_QUERIES.map((q) => (
            <button
              key={q}
              type="button"
              className="wiki-pill-btn"
              onClick={() => void runSearch(q, false)}
            >
              {q}
            </button>
          ))}
        </div>

        {searchErr && <div className="studio-settings-err" style={{ marginTop: 10 }}>{searchErr}</div>}

        {searchRes && (
          <div className="wiki-search-results">
            <div className="wiki-search-meta mono">
              <span>引擎: <strong>{searchRes.engine}</strong>{searchRes.model ? ` (${searchRes.model})` : ""}</span>
              <span>跳数: <strong>{searchRes.hops} Hop(s)</strong></span>
              <span>命中: <strong>{searchRes.hits.length}</strong> 段</span>
              {searchRes.expanded_terms.length > 0 && (
                <span>激活术语: {searchRes.expanded_terms.slice(0, 6).join(", ")}</span>
              )}
              <button type="button" className="wiki-clear-btn" onClick={() => setSearchRes(null)}>
                清除结果
              </button>
            </div>
            {searchRes.hits.length === 0 ? (
              <Empty>未命中相关知识段落</Empty>
            ) : (
              <div className="wiki-hit-grid">
                {searchRes.hits.map((h) => (
                  <button
                    key={h.passage_id}
                    type="button"
                    className="wiki-hit-card"
                    onClick={() => setSelectedPath(h.path)}
                  >
                    <div className="wiki-hit-top">
                      <strong>{h.title}</strong>
                      <span className="mono wiki-hit-score">
                        H{h.hop} · {h.score.toFixed(2)}
                      </span>
                    </div>
                    <div className="wiki-hit-path mono">
                      {h.path} :: {h.heading} (L{h.line_start}-{h.line_end}) · via {h.via}
                    </div>
                    <p>{h.snippet}</p>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </Panel>

      {/* 3-Pane Obsidian Workbench: File Tree | GFM Markdown Reader | Outline TOC & Graph Rail */}
      <div className="wiki-layout">
        <Panel
          className="wiki-sidebar-panel"
          title="Vault 文件树"
          subtitle={
            tree?.vault_dir
              ? `Vault · ${tree.vault_dir.split("/").slice(-2).join("/")}`
              : "加载目录中…"
          }
          action={
            allFolderPaths.length > 0 && (
              <button
                type="button"
                className="wiki-tree-toolbtn"
                onClick={toggleExpandAll}
                title={isAllCollapsed ? "展开全部文件夹" : "折叠全部文件夹"}
              >
                {isAllCollapsed ? "全部展开" : "全部折叠"}
              </button>
            )
          }
        >
          <div className="wiki-tree-filter">
            <Search size={12} />
            <input
              type="text"
              value={treeFilter}
              onChange={(e) => setTreeFilter(e.target.value)}
              placeholder="筛选目录、标题或标签…"
              aria-label="筛选知识库目录"
            />
            {treeFilter && (
              <button
                type="button"
                className="wiki-tree-filter-clear"
                onClick={() => setTreeFilter("")}
                aria-label="清除筛选"
              >
                <X size={12} />
              </button>
            )}
          </div>

          {treeLoading && !tree ? (
            <Empty loading>正在同步 Obsidian 索引…</Empty>
          ) : vaultTree.length === 0 ? (
            <Empty>未找到匹配的笔记</Empty>
          ) : (
            <nav className="wiki-tree" aria-label="Vault 文件树">
              {renderTreeNodes(vaultTree, 0)}
            </nav>
          )}
        </Panel>

        <Panel
          className="wiki-reader-panel"
          title={activeNote?.title || selectedPath}
          subtitle={activeNote ? `${activeNote.path} · ${activeNote.line_count} 行` : "选择左侧笔记阅读"}
          action={
            activeNote && (
              <div className="actions">
                <Tag color="blue">{activeNote.type}</Tag>
                {activeNote.targets.map((t) => (
                  <Tag key={t} color="green">{t}</Tag>
                ))}
              </div>
            )
          }
        >
          {noteLoading && !activeNote ? (
            <Empty loading>正在加载笔记…</Empty>
          ) : !activeNote ? (
            noteError && noteErrorStatus !== 404 ? (
              <div className="empty">
                <Empty>
                  {noteErrorStatus === 409 || noteErrorRetryable
                    ? "笔记正在同步更新，请点击重试"
                    : `加载笔记失败：${noteError}`}
                </Empty>
                <Button variant="outline" size="sm" onClick={refreshNote}>
                  重试加载
                </Button>
              </div>
            ) : (
              <Empty>未找到该笔记</Empty>
            )
          ) : (
            <>
              {noteError && noteErrorStatus !== 404 && (
                <div className="banner-warn" role="alert" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "0.75rem", marginBottom: "0.75rem" }}>
                  <span>
                    {noteErrorStatus === 409 || noteErrorRetryable
                      ? "笔记同步校验冲突（HTTP 409），当前显示的是旧缓存内容"
                      : `刷新笔记失败：${noteError}`}
                  </span>
                  <Button variant="outline" size="sm" onClick={refreshNote}>
                    重试加载
                  </Button>
                </div>
              )}
              {(activeNote.tags.length > 0 || activeNote.horon_refs.length > 0) && (
                <div className="wiki-meta-strip">
                  {activeNote.tags.map((t) => (
                    <button
                      key={t}
                      type="button"
                      className="mini-chip mono wiki-tag-btn"
                      onClick={() => setTreeFilter(t)}
                      title={`按标签 #${t} 筛选左侧目录`}
                    >
                      #{t}
                    </button>
                  ))}
                  {activeNote.horon_refs.map((hr) => (
                    <button
                      key={hr}
                      type="button"
                      className="wiki-horon-chip mono"
                      onClick={onOpenMemory}
                      title="跳转到 Horon 记忆图谱"
                    >
                      <Zap size={11} />
                      <span>{hr}</span>
                    </button>
                  ))}
                </div>
              )}

              <article className="wiki-md-body">
                <ReactMarkdown
                  remarkPlugins={[[remarkGfm, { singleTilde: false }]]}
                  urlTransform={wikiUrlTransform}
                  components={{
                    h1: ({ children }) => {
                      const id = allocHeadingId(plainTextFromNode(children));
                      return <h1 id={id}>{children}</h1>;
                    },
                    h2: ({ children }) => {
                      const id = allocHeadingId(plainTextFromNode(children));
                      return <h2 id={id}>{children}</h2>;
                    },
                    h3: ({ children }) => {
                      const id = allocHeadingId(plainTextFromNode(children));
                      return <h3 id={id}>{children}</h3>;
                    },
                    h4: ({ children }) => {
                      const id = allocHeadingId(plainTextFromNode(children));
                      return <h4 id={id}>{children}</h4>;
                    },
                    table: ({ children }) => (
                      <div className="wiki-table-wrap">
                        <table className="wiki-md-table">{children}</table>
                      </div>
                    ),
                    a: ({ href, children }) => {
                      if (href && href.startsWith("wikilink:")) {
                        const target = decodeURIComponent(href.slice("wikilink:".length));
                        return (
                          <button
                            type="button"
                            className="wiki-inline-link"
                            onClick={() => resolveAndOpen(target)}
                            title={`跳转到 [[${target}]]`}
                          >
                            {children}
                          </button>
                        );
                      }
                      return (
                        <a
                          href={href}
                          target="_blank"
                          rel="noreferrer"
                          className="wiki-ext-link"
                        >
                          {children}
                        </a>
                      );
                    },
                    code: ({ className, children, ...rest }) => {
                      const isBlock = Boolean(className?.startsWith("language-"));
                      return (
                        <code
                          className={isBlock ? `${className} wiki-code-block` : "wiki-inline-code"}
                          {...rest}
                        >
                          {children}
                        </code>
                      );
                    },
                  }}
                >
                  {processedMarkdown}
                </ReactMarkdown>
              </article>
            </>
          )}
        </Panel>

        {/* Right Rail: Document Outline (TOC) + Graph Backlinks & Outgoing */}
        <aside className="wiki-outline-rail" aria-label="文档大纲与双链图谱">
          <div className="wiki-rail-card">
            <div className="wiki-rail-head">
              <ListTree size={13} />
              <span>文档大纲</span>
              <span className="wiki-rail-count mono">{tocHeadings.length}</span>
            </div>
            {tocHeadings.length === 0 ? (
              <div className="wiki-rail-empty">当前文档无子标题</div>
            ) : (
              <nav className="wiki-toc-list" aria-label="章节大纲">
                {tocHeadings.map((h) => (
                  <button
                    key={h.id}
                    type="button"
                    className={
                      `wiki-toc-item is-l${Math.min(4, h.level)}` +
                      (activeHeadingId === h.id ? " is-active" : "")
                    }
                    onClick={() => scrollToHeading(h.id)}
                  >
                    {h.text}
                  </button>
                ))}
              </nav>
            )}
          </div>

          <div className="wiki-rail-card">
            <div className="wiki-rail-head">
              <ArrowLeftRight size={13} />
              <span>反向链接 Backlinks</span>
              <span className="wiki-rail-count mono">{activeLinks?.backlinks.length ?? 0}</span>
            </div>
            {!activeLinks?.backlinks.length ? (
              <div className="wiki-rail-empty">暂无其他笔记引用本页</div>
            ) : (
              <div className="wiki-rail-links">
                {activeLinks.backlinks.map((b) => (
                  <button
                    key={b.src_path}
                    type="button"
                    className="wiki-rail-link-btn"
                    onClick={() => setSelectedPath(b.src_path)}
                  >
                    <FileText size={12} />
                    <span>{b.title || b.src_path}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="wiki-rail-card">
            <div className="wiki-rail-head">
              <Link2 size={13} />
              <span>出链 Outgoing</span>
              <span className="wiki-rail-count mono">{activeLinks?.outgoing.length ?? 0}</span>
            </div>
            {!activeLinks?.outgoing.length ? (
              <div className="wiki-rail-empty">本页暂无出链引用</div>
            ) : (
              <div className="wiki-rail-links">
                {activeLinks.outgoing.map((o) => (
                  <button
                    key={o.dst_target}
                    type="button"
                    className="wiki-rail-link-btn"
                    onClick={() => resolveAndOpen(o.dst_path || o.dst_target)}
                  >
                    <Link2 size={12} />
                    <span>{o.label || o.dst_target}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        </aside>
      </div>

      <Modal open={composeOpen} onClose={() => setComposeOpen(false)} title="新建或追加 Obsidian 笔记">
        <form className="studio-settings-form" onSubmit={(e) => void handleSaveNote(e)}>
          <label className="studio-settings-field">
            <span>Vault 相对路径（如 02_literature/bindcraft2_notes.md）</span>
            <input
              type="text"
              className="mono"
              value={newPath}
              onChange={(e) => {
                setNewPath(e.target.value);
                setConfirmOverwrite(false);
              }}
              required
            />
          </label>
          {existingNoteMatch && !newSection.trim() && (
            <div className="studio-settings-err" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span>
                检测到已有笔记 <strong className="mono">{existingNoteMatch.path}</strong>（{existingNoteMatch.line_count} 行）：
              </span>
              <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                  <input
                    type="radio"
                    name="wiki-write-mode"
                    checked={writeMode === "append"}
                    onChange={() => {
                      setWriteMode("append");
                      setConfirmOverwrite(false);
                    }}
                  />
                  <span>追加到末尾（推荐）</span>
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                  <input
                    type="radio"
                    name="wiki-write-mode"
                    checked={writeMode === "overwrite"}
                    onChange={() => setWriteMode("overwrite")}
                  />
                  <span>整页覆盖</span>
                </label>
                {writeMode === "overwrite" && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={confirmOverwrite}
                      onChange={(e) => setConfirmOverwrite(e.target.checked)}
                    />
                    <span>我确认覆盖原内容</span>
                  </label>
                )}
              </div>
            </div>
          )}
          <div className="studio-settings-row2">
            <label className="studio-settings-field">
              <span>笔记标题（新建时）</span>
              <input
                type="text"
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder="例如：BindCraft2 VHH 适用性调研"
              />
            </label>
            <label className="studio-settings-field">
              <span>追加到章节（可选，留空覆盖/新建）</span>
              <input
                type="text"
                value={newSection}
                onChange={(e) => setNewSection(e.target.value)}
                placeholder="例如：核心发现"
              />
            </label>
          </div>
          <label className="studio-settings-field">
            <span>Markdown 正文（支持 GFM 表格与 [[wikilinks]]）</span>
            <textarea
              rows={8}
              className="mono"
              value={newContent}
              onChange={(e) => setNewContent(e.target.value)}
              placeholder="- 记录可证伪的调研结论与 [[04_models_and_recipes/Multi_Engine_Selection]] 关联…"
              required
            />
          </label>
          <div className="studio-settings-footer">
            <span className="muted" style={{ fontSize: 11.5 }}>
              <BookOpen size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              保存后自动写入 log.md 并同步 FTS5 索引
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <Button type="button" variant="outline" size="sm" onClick={() => setComposeOpen(false)}>
                取消
              </Button>
              <Button type="submit" size="sm" disabled={savingNote}>
                {savingNote ? "保存中…" : "写入 Vault"}
              </Button>
            </div>
          </div>
        </form>
      </Modal>
    </div>
  );
}

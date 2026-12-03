import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeftRight,
  BookOpen,
  FilePlus2,
  FileText,
  FolderOpen,
  Link2,
  Search,
  Sparkles,
  Zap,
} from "lucide-react";
import { Button, Empty, Modal, Panel, Tag, useToast } from "./ui";
import {
  fetchJson,
  postJson,
  useApiResource,
  type WikiNoteResponse,
  type WikiSearchResult,
  type WikiTreeResponse,
} from "./api";

const WIKI_QUICK_QUERIES = [
  "TFR1 爆显存怎么处理以及遇到 NO_CONTACT 该换什么模型",
  "什么时候切 BindCraft2 或 PPIFlow 替代 RFD4",
  "0.008 噪声带与 5-seed 晋级判据",
  "VHH 局部 CDR 精修适用条件与早停规则",
];

const FOLDER_LABELS: Record<string, string> = {
  "": "根目录",
  "01_targets": "01 · 靶点科研档案",
  "02_literature": "02 · 文献与前沿调研",
  "03_experiments": "03 · 实验分析与复盘",
  "04_models_and_recipes": "04 · 模型画像与配方",
  "05_rsi_proposals": "05 · RSI 进化提案",
  _templates: "_templates · 笔记模板",
};

function renderMarkdownWithWikilinks(
  content: string,
  onNavigateLink: (target: string) => void,
) {
  const lines = content.replace(/^---\s*\n[\s\S]*?\n---\s*\n?/, "").split("\n");
  const renderInline = (line: string, keyPrefix: string) => {
    const parts: React.ReactNode[] = [];
    const re = /\[\[([^\[\]|#]+)(?:#[^\[\]|]+)?(?:\|([^\[\]]+))?\]\]|`([^`]+)`|\*\*([^*]+)\*\*/g;
    let last = 0;
    let m: RegExpExecArray | null;
    let idx = 0;
    while ((m = re.exec(line)) !== null) {
      if (m.index > last) parts.push(line.slice(last, m.index));
      if (m[1]) {
        const tgt = m[1].trim();
        const label = (m[2] || tgt).trim();
        parts.push(
          <button
            key={`${keyPrefix}-wl-${idx++}`}
            type="button"
            className="wiki-inline-link"
            onClick={() => onNavigateLink(tgt)}
          >
            {label}
          </button>,
        );
      } else if (m[3]) {
        parts.push(
          <code key={`${keyPrefix}-cd-${idx++}`} className="wiki-inline-code">
            {m[3]}
          </code>,
        );
      } else if (m[4]) {
        parts.push(<strong key={`${keyPrefix}-b-${idx++}`}>{renderInline(m[4], `${keyPrefix}-bi-${idx}`)}</strong>);
      }
      last = m.index + m[0].length;
    }
    if (last < line.length) parts.push(line.slice(last));
    return parts;
  };

  return (
    <div className="wiki-md-body">
      {lines.map((line, i) => {
        const t = line.trim();
        if (!t) return <div key={i} style={{ height: 8 }} />;
        if (t.startsWith("### ")) return <h4 key={i}>{renderInline(t.slice(4), `h3-${i}`)}</h4>;
        if (t.startsWith("## ")) return <h3 key={i}>{renderInline(t.slice(3), `h2-${i}`)}</h3>;
        if (t.startsWith("# ")) return <h2 key={i}>{renderInline(t.slice(2), `h1-${i}`)}</h2>;
        if (t.startsWith("> ")) return <blockquote key={i}>{renderInline(t.slice(2), `bq-${i}`)}</blockquote>;
        if (t.startsWith("- ") || t.startsWith("* ")) {
          return (
            <div key={i} className="wiki-md-li">
              <span className="wiki-md-bullet">•</span>
              <span>{renderInline(t.slice(2), `li-${i}`)}</span>
            </div>
          );
        }
        return <p key={i}>{renderInline(line, `p-${i}`)}</p>;
      })}
    </div>
  );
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
  const [savingNote, setSavingNote] = useState(false);

  useEffect(() => {
    if (initialPath) setSelectedPath(initialPath);
  }, [initialPath]);

  const { data: noteData, loading: noteLoading } = useApiResource<WikiNoteResponse>(
    selectedPath ? `/api/wiki/note?path=${encodeURIComponent(selectedPath)}` : null,
    0,
    epoch + localEpoch,
  );

  const groupedNotes = useMemo(() => {
    const groups = new Map<string, WikiTreeResponse["notes"]>();
    for (const n of tree?.notes || []) {
      const f = n.folder || "";
      const list = groups.get(f) || [];
      list.push(n);
      groups.set(f, list);
    }
    return [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [tree]);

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
        (n) => n.path.split("/").pop()?.replace(/\.md$/i, "").toLowerCase() === clean.split("/").pop()?.toLowerCase(),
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
    setSavingNote(true);
    try {
      const res = await postJson<{ ok: boolean; note: WikiNoteResponse["note"] }>("/api/wiki/write", {
        path: newPath.trim(),
        title: newTitle.trim() || undefined,
        section: newSection.trim() || undefined,
        append: Boolean(newSection.trim()),
        content: newContent,
      });
      setComposeOpen(false);
      setNewContent("");
      setNewSection("");
      setSelectedPath(res.note.path);
      setLocalEpoch((n) => n + 1);
      toast(`已写入并增量索引 ${res.note.path}`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "写入笔记失败");
    } finally {
      setSavingNote(false);
    }
  };

  const activeNote = noteData?.note;
  const activeLinks = noteData?.links;

  return (
    <div className="fw-page">
      <div className="page-heading">
        <div>
          <div className="eyebrow">OBSIDIAN RESEARCH VAULT · EMBEDDING-FREE SAG2-WIKI</div>
          <h1>科研知识库（Obsidian Vault）</h1>
          <p>
            纯 Markdown + YAML Frontmatter + <code>[[wikilinks]]</code> 双向图谱 · 零向量库 · BM25 隐式超图 + JEV 多跳检索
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

      {/* Main Split: Obsidian Tree (left) + Note Reader & Backlinks (right) */}
      <div className="wiki-layout">
        <Panel
          className="wiki-sidebar-panel"
          title="Vault 目录"
          subtitle={
            tree?.vault_dir
              ? `Obsidian Vault：${tree.vault_dir.split("/").slice(-2).join("/")}`
              : "加载目录中…"
          }
        >
          {treeLoading && !tree ? (
            <Empty loading>正在同步 Obsidian 索引…</Empty>
          ) : (
            <div className="wiki-tree">
              {groupedNotes.map(([folder, notes]) => (
                <div key={folder || "_root"} className="wiki-folder-group">
                  <div className="wiki-folder-title">
                    <FolderOpen size={13} />
                    <span>{FOLDER_LABELS[folder] || folder}</span>
                  </div>
                  {notes.map((n) => (
                    <button
                      key={n.path}
                      type="button"
                      className={"wiki-tree-item" + (selectedPath === n.path ? " is-active" : "")}
                      onClick={() => setSelectedPath(n.path)}
                    >
                      <FileText size={13} />
                      <span className="wiki-tree-name">{n.title || n.path}</span>
                      <small className="mono">{n.line_count}L</small>
                    </button>
                  ))}
                </div>
              ))}
            </div>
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
            <Empty>未找到该笔记</Empty>
          ) : (
            <>
              {(activeNote.tags.length > 0 || activeNote.horon_refs.length > 0) && (
                <div className="wiki-meta-strip">
                  {activeNote.tags.map((t) => (
                    <span key={t} className="mini-chip mono">#{t}</span>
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

              {renderMarkdownWithWikilinks(activeNote.content, resolveAndOpen)}

              {activeLinks && (activeLinks.outgoing.length > 0 || activeLinks.backlinks.length > 0) && (
                <div className="wiki-links-footer">
                  {activeLinks.outgoing.length > 0 && (
                    <div className="wiki-link-group">
                      <span className="wiki-link-label">
                        <Link2 size={12} /> 出链 ({activeLinks.outgoing.length})
                      </span>
                      <div className="wiki-link-chips">
                        {activeLinks.outgoing.map((o) => (
                          <button
                            key={o.dst_target}
                            type="button"
                            className="wiki-inline-link"
                            onClick={() => resolveAndOpen(o.dst_path || o.dst_target)}
                          >
                            {o.label || o.dst_target}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                  {activeLinks.backlinks.length > 0 && (
                    <div className="wiki-link-group">
                      <span className="wiki-link-label">
                        <ArrowLeftRight size={12} /> 反向链接 Backlinks ({activeLinks.backlinks.length})
                      </span>
                      <div className="wiki-link-chips">
                        {activeLinks.backlinks.map((b) => (
                          <button
                            key={b.src_path}
                            type="button"
                            className="wiki-inline-link"
                            onClick={() => setSelectedPath(b.src_path)}
                          >
                            {b.title || b.src_path}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </Panel>
      </div>

      <Modal open={composeOpen} onClose={() => setComposeOpen(false)} title="新建或追加 Obsidian 笔记">
        <form className="studio-settings-form" onSubmit={(e) => void handleSaveNote(e)}>
          <label className="studio-settings-field">
            <span>Vault 相对路径（如 02_literature/bindcraft2_notes.md）</span>
            <input
              type="text"
              className="mono"
              value={newPath}
              onChange={(e) => setNewPath(e.target.value)}
              required
            />
          </label>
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
            <span>Markdown 正文（支持 [[wikilinks]]）</span>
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

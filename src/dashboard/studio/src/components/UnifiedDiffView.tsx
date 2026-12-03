import { useMemo, useState } from "react";
import { ChevronDown, ChevronUp, FileDiff } from "lucide-react";
import type { ReviewSnapshotItem } from "../api";

export interface DiffRow {
  type: "same" | "add" | "del" | "fold";
  oldLine?: number;
  newLine?: number;
  text: string;
  hiddenCount?: number;
}

export interface DiffSection {
  id: string;
  label: string;
  rows: DiffRow[];
  added: number;
  removed: number;
  isNewEntity?: boolean;
}

const POLICY_FIELD_LABELS: Record<string, string> = {
  gen_eval_slot_ratio: "生成/评测卡位占比",
  explore_share: "探索预算占比",
  ucb_c: "UCB1 探索系数",
  cluster_cap_frac: "单簇占比上限",
  noise_band: "官方评测噪声带",
  stagnant_limit: "停滞换臂轮次阈值",
  promote_min_ipsae: "晋级最低 ipSAE_min",
};

const POLICY_ORDER = [
  "gen_eval_slot_ratio",
  "explore_share",
  "ucb_c",
  "cluster_cap_frac",
  "noise_band",
  "stagnant_limit",
  "promote_min_ipsae",
];

const CONCEPT_META_KEYS = [
  ["name", "概念 ID"],
  ["display_title", "中文标题"],
  ["role", "神经角色"],
  ["kind", "经验类别"],
  ["target_id", "作用域靶点"],
  ["kb_path", "关联知识库"],
  ["tags", "标签"],
  ["status", "状态"],
] as const;

export function computeLcsDiff(oldLines: string[], newLines: string[]): DiffRow[] {
  const n = oldLines.length;
  const m = newLines.length;
  if (n === 0 && m === 0) return [];
  if (n === 0) {
    return newLines.map((text, idx) => ({ type: "add", newLine: idx + 1, text }));
  }
  if (m === 0) {
    return oldLines.map((text, idx) => ({ type: "del", oldLine: idx + 1, text }));
  }

  // Trim identical prefix & suffix for speed and clean anchoring
  let prefix = 0;
  while (prefix < n && prefix < m && oldLines[prefix] === newLines[prefix]) {
    prefix += 1;
  }
  let suffix = 0;
  while (
    suffix < n - prefix &&
    suffix < m - prefix &&
    oldLines[n - 1 - suffix] === newLines[m - 1 - suffix]
  ) {
    suffix += 1;
  }

  const midOld = oldLines.slice(prefix, n - suffix);
  const midNew = newLines.slice(prefix, m - suffix);
  const aLen = midOld.length;
  const bLen = midNew.length;

  const out: DiffRow[] = [];
  for (let i = 0; i < prefix; i++) {
    out.push({ type: "same", oldLine: i + 1, newLine: i + 1, text: oldLines[i] });
  }

  if (aLen * bLen <= 250_000) {
    // Standard O(aLen * bLen) LCS DP table
    const stride = bLen + 1;
    const dp = new Int32Array((aLen + 1) * stride);
    for (let i = aLen - 1; i >= 0; i--) {
      const rowOff = i * stride;
      const nextOff = (i + 1) * stride;
      for (let j = bLen - 1; j >= 0; j--) {
        if (midOld[i] === midNew[j]) {
          dp[rowOff + j] = dp[nextOff + j + 1] + 1;
        } else {
          const down = dp[nextOff + j];
          const right = dp[rowOff + j + 1];
          dp[rowOff + j] = down >= right ? down : right;
        }
      }
    }

    let i = 0;
    let j = 0;
    while (i < aLen && j < bLen) {
      if (midOld[i] === midNew[j]) {
        out.push({
          type: "same",
          oldLine: prefix + i + 1,
          newLine: prefix + j + 1,
          text: midOld[i],
        });
        i += 1;
        j += 1;
      } else if (dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
        out.push({ type: "del", oldLine: prefix + i + 1, text: midOld[i] });
        i += 1;
      } else {
        out.push({ type: "add", newLine: prefix + j + 1, text: midNew[j] });
        j += 1;
      }
    }
    while (i < aLen) {
      out.push({ type: "del", oldLine: prefix + i + 1, text: midOld[i] });
      i += 1;
    }
    while (j < bLen) {
      out.push({ type: "add", newLine: prefix + j + 1, text: midNew[j] });
      j += 1;
    }
  } else {
    // Safe fallback for oversized text blocks
    for (let i = 0; i < aLen; i++) {
      out.push({ type: "del", oldLine: prefix + i + 1, text: midOld[i] });
    }
    for (let j = 0; j < bLen; j++) {
      out.push({ type: "add", newLine: prefix + j + 1, text: midNew[j] });
    }
  }

  for (let k = 0; k < suffix; k++) {
    const oi = n - suffix + k;
    const ni = m - suffix + k;
    out.push({ type: "same", oldLine: oi + 1, newLine: ni + 1, text: oldLines[oi] });
  }

  return out;
}

export function foldDiffRows(rows: DiffRow[], context = 2): DiffRow[] {
  const changed = new Set<number>();
  rows.forEach((r, idx) => {
    if (r.type === "add" || r.type === "del") {
      for (let k = Math.max(0, idx - context); k <= Math.min(rows.length - 1, idx + context); k++) {
        changed.add(k);
      }
    }
  });
  if (changed.size === 0) return rows;

  const folded: DiffRow[] = [];
  let hidden = 0;
  for (let i = 0; i < rows.length; i++) {
    if (changed.has(i)) {
      if (hidden > 0) {
        folded.push({
          type: "fold",
          text: `已折叠 ${hidden} 行未变更上下文`,
          hiddenCount: hidden,
        });
        hidden = 0;
      }
      folded.push(rows[i]);
    } else {
      hidden += 1;
    }
  }
  if (hidden > 0) {
    folded.push({
      type: "fold",
      text: `已折叠 ${hidden} 行未变更上下文`,
      hiddenCount: hidden,
    });
  }
  return folded;
}

function fmtScalar(v: unknown): string {
  if (v === null || v === undefined) return "null";
  if (typeof v === "string") return v;
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  if (Array.isArray(v)) {
    if (v.length === 0) return "[]";
    if (v.every((item) => typeof item !== "object" || item === null)) {
      return `[${v.map((item) => String(item)).join(", ")}]`;
    }
  }
  return JSON.stringify(v);
}

function formatPolicyLines(obj: Record<string, unknown> | null | undefined): string[] {
  if (!obj || typeof obj !== "object") return [];
  const lines: string[] = [];
  const seen = new Set<string>();

  for (const key of POLICY_ORDER) {
    if (key in obj) {
      seen.add(key);
      const zh = POLICY_FIELD_LABELS[key];
      lines.push(`${key} (${zh}): ${fmtScalar(obj[key])}`);
    }
  }

  for (const key of Object.keys(obj).sort()) {
    if (seen.has(key) || key === "engine_weights") continue;
    seen.add(key);
    const val = obj[key];
    if (val && typeof val === "object" && !Array.isArray(val)) {
      lines.push(`${key}:`);
      for (const [subK, subV] of Object.entries(val as Record<string, unknown>).sort(([a], [b]) =>
        a.localeCompare(b),
      )) {
        lines.push(`  ${subK}: ${fmtScalar(subV)}`);
      }
    } else {
      lines.push(`${key}: ${fmtScalar(val)}`);
    }
  }

  const weights = obj.engine_weights;
  if (weights && typeof weights === "object" && !Array.isArray(weights)) {
    lines.push("engine_weights (多模型探索权重):");
    for (const [mode, w] of Object.entries(weights as Record<string, unknown>).sort(([a], [b]) =>
      a.localeCompare(b),
    )) {
      lines.push(`  ${mode}: ${fmtScalar(w)}`);
    }
  }
  return lines;
}

function formatObjectYamlLines(obj: Record<string, unknown> | null | undefined, indent = ""): string[] {
  if (!obj || typeof obj !== "object") return [];
  const lines: string[] = [];
  for (const key of Object.keys(obj).sort()) {
    const val = obj[key];
    if (val === undefined) continue;
    if (typeof val === "string" && val.includes("\n")) {
      lines.push(`${indent}${key}: |`);
      for (const l of val.split("\n")) lines.push(`${indent}  ${l}`);
    } else if (val && typeof val === "object" && !Array.isArray(val)) {
      const sub = Object.entries(val as Record<string, unknown>);
      if (sub.length === 0) {
        lines.push(`${indent}${key}: {}`);
      } else {
        lines.push(`${indent}${key}:`);
        lines.push(...formatObjectYamlLines(val as Record<string, unknown>, `${indent}  `));
      }
    } else {
      lines.push(`${indent}${key}: ${fmtScalar(val)}`);
    }
  }
  return lines;
}

function formatConceptMeta(obj: Record<string, unknown> | null | undefined): string[] {
  if (!obj) return [];
  const lines: string[] = [];
  const evidence = (obj.evidence && typeof obj.evidence === "object" ? obj.evidence : {}) as Record<
    string,
    unknown
  >;
  for (const [key, zh] of CONCEPT_META_KEYS) {
    const val = key === "display_title" ? (obj[key] ?? evidence.display_title) : obj[key];
    if (val === undefined || val === null || val === "") continue;
    lines.push(`${zh} (${key}): ${fmtScalar(val)}`);
  }
  if (obj.when_to_read) {
    lines.push(`何时阅读 (when_to_read): ${String(obj.when_to_read)}`);
  }
  for (const hookKey of ["tool_guard", "sensor_hook", "policy_trigger"] as const) {
    const hv = obj[hookKey];
    if (hv && typeof hv === "object") {
      lines.push(`${hookKey}:`);
      lines.push(...formatObjectYamlLines(hv as Record<string, unknown>, "  "));
    }
  }
  return lines;
}

function parseUnifiedPatch(patchText: string): DiffRow[] {
  const rows: DiffRow[] = [];
  let oldLn = 1;
  let newLn = 1;
  for (const raw of patchText.split("\n")) {
    const hunk = raw.match(/^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@/);
    if (hunk) {
      oldLn = Number(hunk[1]);
      newLn = Number(hunk[2]);
      rows.push({ type: "fold", text: raw });
      continue;
    }
    if (raw.startsWith("---") || raw.startsWith("+++") || raw.startsWith("diff --git")) {
      continue;
    }
    if (raw.startsWith("+")) {
      rows.push({ type: "add", newLine: newLn++, text: raw.slice(1) });
    } else if (raw.startsWith("-")) {
      rows.push({ type: "del", oldLine: oldLn++, text: raw.slice(1) });
    } else {
      const txt = raw.startsWith(" ") ? raw.slice(1) : raw;
      rows.push({ type: "same", oldLine: oldLn++, newLine: newLn++, text: txt });
    }
  }
  return rows;
}

function makeSection(id: string, label: string, oldLines: string[], newLines: string[], isNewEntity = false): DiffSection {
  const rows = computeLcsDiff(oldLines, newLines);
  let added = 0;
  let removed = 0;
  for (const r of rows) {
    if (r.type === "add") added += 1;
    else if (r.type === "del") removed += 1;
  }
  return { id, label, rows, added, removed, isNewEntity };
}

export function buildReviewDiffSections(review: ReviewSnapshotItem): DiffSection[] {
  const before = (review.before && typeof review.before === "object" ? review.before : null) as Record<
    string,
    unknown
  > | null;
  const after = (review.after && typeof review.after === "object" ? review.after : {}) as Record<
    string,
    unknown
  >;
  const isNew = before === null;

  if (review.entity_type === "policy") {
    const policyLabel =
      review.entity_key && review.entity_key !== "strategy_policy"
        ? `strategy_policy · ${review.entity_key}`
        : "strategy_policy.yaml";
    return [
      makeSection(
        "policy",
        policyLabel,
        formatPolicyLines(before),
        formatPolicyLines(after),
        isNew,
      ),
    ];
  }

  if (review.entity_type === "concept") {
    const sections: DiffSection[] = [];
    const metaSec = makeSection(
      "concept-meta",
      `概念属性 · ${String(after.name || before?.name || review.entity_key)}`,
      formatConceptMeta(before),
      formatConceptMeta(after),
      isNew,
    );
    if (metaSec.rows.length > 0) sections.push(metaSec);

    const oldBody = typeof before?.content === "string" ? before.content.split("\n") : [];
    const newBody = typeof after.content === "string" ? after.content.split("\n") : [];
    if (oldBody.length > 0 || newBody.length > 0) {
      const bodySec = makeSection("concept-body", "经验正文 (content)", oldBody, newBody, isNew);
      if (bodySec.added > 0 || bodySec.removed > 0 || sections.length === 0) {
        sections.push(bodySec);
      }
    }
    return sections;
  }

  if (review.entity_type === "l3b_patch") {
    const patchStr =
      typeof after.diff === "string"
        ? after.diff
        : typeof after.patch === "string"
          ? after.patch
          : "";
    if (patchStr.trim()) {
      const rows = parseUnifiedPatch(patchStr);
      const added = rows.filter((r) => r.type === "add").length;
      const removed = rows.filter((r) => r.type === "del").length;
      return [{ id: "patch", label: `L3b 沙盒补丁 · ${review.entity_key}`, rows, added, removed }];
    }
  }

  if (typeof before?.content === "string" || typeof after.content === "string") {
    const oldLines = typeof before?.content === "string" ? before.content.split("\n") : [];
    const newLines = typeof after.content === "string" ? after.content.split("\n") : [];
    return [
      makeSection(
        "markdown",
        `${review.entity_key || review.entity_type}`,
        oldLines,
        newLines,
        isNew,
      ),
    ];
  }

  return [
    makeSection(
      "generic",
      `${review.entity_type} · ${review.entity_key}`,
      formatObjectYamlLines(before),
      formatObjectYamlLines(after),
      isNew,
    ),
  ];
}

/** Highlights changed prefix/suffix between paired del & add lines (GitHub-style intra-line diff) */
function renderInlineEmphasis(text: string, peerText: string | undefined, kind: "add" | "del") {
  if (!peerText || peerText === text) return text || " ";
  let start = 0;
  const maxPrefix = Math.min(text.length, peerText.length);
  while (start < maxPrefix && text[start] === peerText[start]) {
    start += 1;
  }
  let end = 0;
  const maxSuffix = Math.min(text.length - start, peerText.length - start);
  while (
    end < maxSuffix &&
    text[text.length - 1 - end] === peerText[peerText.length - 1 - end]
  ) {
    end += 1;
  }
  // Only show inline emphasis when there is a meaningful shared prefix/suffix
  if (start === 0 && end === 0) return text;
  const pre = text.slice(0, start);
  const mid = text.slice(start, text.length - end);
  const post = text.slice(text.length - end);
  if (!mid) return text;
  return (
    <>
      {pre}
      <mark className={kind === "add" ? "udiff-hl-add" : "udiff-hl-del"}>{mid}</mark>
      {post}
    </>
  );
}

export function UnifiedDiffView({ review }: { review: ReviewSnapshotItem }) {
  const [showAllContext, setShowAllContext] = useState(false);

  const sections = useMemo(() => buildReviewDiffSections(review), [review]);
  const totals = useMemo(() => {
    let added = 0;
    let removed = 0;
    for (const s of sections) {
      added += s.added;
      removed += s.removed;
    }
    return { added, removed };
  }, [sections]);

  // 5-block GitHub-style diffstat bar
  const totalChanges = Math.max(1, totals.added + totals.removed);
  const greenBlocks =
    totals.added === 0 ? 0 : Math.max(1, Math.round((totals.added / totalChanges) * 5));
  const redBlocks =
    totals.removed === 0
      ? 0
      : Math.max(1, Math.min(5 - greenBlocks, Math.round((totals.removed / totalChanges) * 5)));
  const neutralBlocks = Math.max(0, 5 - greenBlocks - redBlocks);

  return (
    <div className="udiff-wrap" data-testid="unified-diff-view">
      {sections.map((sec) => {
        const displayRows = showAllContext ? sec.rows : foldDiffRows(sec.rows, 2);
        const hasFolded = !showAllContext && displayRows.some((r) => r.type === "fold");
        const hasChanges = sec.added > 0 || sec.removed > 0;

        return (
          <div key={sec.id} className="udiff-box">
            <div className="udiff-header">
              <div className="udiff-header-left">
                <FileDiff size={13} />
                <span className="udiff-file mono">{sec.label}</span>
                {sec.isNewEntity && <span className="udiff-new-pill">新建实体</span>}
              </div>
              <div className="udiff-header-right">
                <span className="udiff-stat-add mono">+{sec.added}</span>
                <span className="udiff-stat-del mono">-{sec.removed}</span>
                <span className="udiff-stat-blocks" aria-hidden="true">
                  {Array.from({ length: greenBlocks }).map((_, i) => (
                    <i key={`g-${i}`} className="is-add" />
                  ))}
                  {Array.from({ length: redBlocks }).map((_, i) => (
                    <i key={`r-${i}`} className="is-del" />
                  ))}
                  {Array.from({ length: neutralBlocks }).map((_, i) => (
                    <i key={`n-${i}`} />
                  ))}
                </span>
                {(hasFolded || showAllContext) && (
                  <button
                    type="button"
                    className="udiff-toggle-btn"
                    onClick={() => setShowAllContext((v) => !v)}
                  >
                    {showAllContext ? (
                      <>
                        <ChevronUp size={12} />
                        <span>仅看变更</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown size={12} />
                        <span>展开全部上下文</span>
                      </>
                    )}
                  </button>
                )}
              </div>
            </div>

            {!hasChanges && sec.rows.length > 0 ? (
              <div className="udiff-empty-note">变更前后内容一致（无文本行差异）</div>
            ) : (
              <div className="udiff-body mono" role="region" aria-label={`变更差异 ${sec.label}`}>
                {displayRows.map((row, idx) => {
                  if (row.type === "fold") {
                    return (
                      <button
                        key={`fold-${idx}`}
                        type="button"
                        className="udiff-fold-row"
                        onClick={() => setShowAllContext(true)}
                      >
                        <span>⋯ {row.text}（点击展开全部）⋯</span>
                      </button>
                    );
                  }

                  // Pair adjacent single del + add lines for intra-line emphasis
                  let peerText: string | undefined;
                  if (row.type === "del" && displayRows[idx + 1]?.type === "add") {
                    peerText = displayRows[idx + 1].text;
                  } else if (row.type === "add" && displayRows[idx - 1]?.type === "del") {
                    peerText = displayRows[idx - 1].text;
                  }

                  const sign = row.type === "add" ? "+" : row.type === "del" ? "-" : " ";
                  return (
                    <div key={`${row.type}-${idx}`} className={`udiff-line is-${row.type}`}>
                      <span className="udiff-ln">{row.oldLine ?? ""}</span>
                      <span className="udiff-ln">{row.newLine ?? ""}</span>
                      <span className="udiff-sign">{sign}</span>
                      <span className="udiff-code">
                        {row.type === "add" || row.type === "del"
                          ? renderInlineEmphasis(row.text, peerText, row.type)
                          : row.text || " "}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

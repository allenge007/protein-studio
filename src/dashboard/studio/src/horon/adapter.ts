import type { MemoryConcept, MemoryOverview, RecallHit } from "../api";

export type Role = "plain" | "sensor" | "logic" | "guard" | "trigger";
export type Lifespan = "turn" | "session" | "permanent";
export type ActivationType = "CHAIN" | "AND" | "OR";

export const OVERSIZE_BYTES = 2000;

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  return `${kb >= 10 ? Math.round(kb) : kb.toFixed(1)} KB`;
}

export function stateLabel(role: Role, isActive?: number): string {
  const lit = Boolean(isActive);
  if (role === "guard") return lit ? "已放行" : "守卫拦截中";
  if (role === "sensor") return lit ? "已点亮" : "监听待命";
  if (role === "trigger") return lit ? "已激发" : "策略反射待命";
  return lit ? "已点亮" : "未点亮";
}

export interface HoronGraphNode {
  id: number;
  name: string;
  display_title: string;
  summary: string;
  kind: string;
  role: Role;
  is_active: number;
  target_id?: string | null;
  kb_path?: string;
  when_to_read: string | null;
  degree: number;
  tags: string[];
  byte_size: number;
  recallScore?: number;
  x?: number;
  y?: number;
  vx?: number;
  vy?: number;
}

export interface HoronGraphLink {
  source: number | HoronGraphNode;
  target: number | HoronGraphNode;
  relation_id: number;
  status: string | null;
  kind: "directed" | "undirected" | "or" | "inhibition" | "association";
  weight?: number;
}

export interface HoronGraphData {
  nodes: HoronGraphNode[];
  links: HoronGraphLink[];
}

export interface HoronSensorHookDetail {
  id: number;
  event_type: string;
  tool: string | null;
  match_pattern: string;
  jev_questions: string[];
  jev_threshold: number | null;
}

export interface HoronToolGuardDetail {
  id: number;
  tool: string;
  args_pattern: string | null;
  action: string;
}

export interface HoronInhibitionDetail {
  target_concept_id: number;
  inhibitor_concept_id: number;
  inhibitor_name?: string | null;
  inhibitor_title?: string | null;
  target_name?: string | null;
  target_title?: string | null;
}

export interface HoronTransitionSuggestion {
  concept_id: number;
  concept_name: string;
  display_title?: string;
  weight: number;
  when_to_read?: string | null;
  role?: Role;
  is_active?: number;
}

export interface HoronConceptDetail {
  id: number;
  name: string;
  display_title: string;
  kind: string;
  target_id?: string | null;
  content: string | null;
  kb_path?: string;
  pending_approval?: number;
  role: Role;
  is_active: number;
  when_to_read: string | null;
  byte_size: number;
  tags: string[];
  hit_count: number;
  help_count: number;
  fail_count: number;
  block_count: number;
  recallScore?: number;
  sensor_hooks: HoronSensorHookDetail[];
  tool_guards: HoronToolGuardDetail[];
  policy_trigger?: MemoryConcept["policy_trigger"];
  inhibitions: HoronInhibitionDetail[];
  inhibiting: HoronInhibitionDetail[];
  suggested_next: HoronTransitionSuggestion[];
}

export interface HoronNeighborNode {
  id: number;
  name: string;
  when_to_read: string | null;
  degree: number;
  byte_size: number;
  role: Role;
  is_active: number;
}

export interface HoronNeighborhoodData {
  focal: HoronConceptDetail;
  neighbors: HoronNeighborNode[];
  internal_links: {
    source: number;
    target: number;
    relation_id: number;
    relation_name?: string;
    status: string | null;
    kind: "directed" | "undirected" | "inhibition";
  }[];
  incoming: HoronTransitionSuggestion[];
}

function toRole(raw?: string): Role {
  if (raw === "sensor" || raw === "guard" || raw === "logic" || raw === "trigger") return raw;
  return "plain";
}

export function deriveDisplayTitle(c: Pick<MemoryConcept, "name" | "when_to_read" | "content" | "evidence">): string {
  const evTitle = typeof c.evidence?.display_title === "string" ? c.evidence.display_title.trim() : "";
  if (evTitle) return evTitle;
  const bracket = String(c.content || "").match(/【([^】]{2,20})】/);
  if (bracket?.[1]) return bracket[1].trim();
  const wtr = String(c.when_to_read || "")
    .replace(/^(?:仅在|当某靶点|当近期批次|当系统已经为当前停滞靶点|当官方|当|在|任何尝试|给)\s*/g, "")
    .replace(/(?:时点亮|前必读|时阅读|前阅读).*$/g, "")
    .trim();
  if (wtr) {
    const firstClause = wtr.split(/[，。；、（(]/)[0]?.trim() || wtr;
    return firstClause.length > 14 ? `${firstClause.slice(0, 13)}…` : firstClause;
  }
  return c.name;
}

export function deriveShortSummary(c: Pick<MemoryConcept, "when_to_read" | "content">): string {
  const raw = String(c.when_to_read || c.content || "").replace(/【[^】]+】/g, "").trim();
  if (!raw) return "";
  const clean = raw.replace(/\s+/g, " ");
  return clean.length > 22 ? `${clean.slice(0, 21)}…` : clean;
}

function byteLength(text: string | null | undefined): number {
  if (!text) return 0;
  try {
    return new TextEncoder().encode(text).length;
  } catch {
    return text.length;
  }
}

export function buildRecallMap(hits: RecallHit[] | undefined): Map<number, RecallHit> {
  const m = new Map<number, RecallHit>();
  if (!hits) return m;
  for (const h of hits) {
    const prev = m.get(h.id);
    if (!prev || h.score > prev.score) m.set(h.id, h);
  }
  return m;
}

export function isLitNode(concept: MemoryConcept, recallMap: Map<number, RecallHit>): number {
  if (concept.is_active) return 1;
  const hit = recallMap.get(concept.id);
  if (hit && hit.score >= 0.35) return 1;
  return 0;
}

export function buildHoronGraph(
  mem: MemoryOverview | null | undefined,
  recallHits?: RecallHit[],
): HoronGraphData {
  if (!mem) return { nodes: [], links: [] };
  const recallMap = buildRecallMap(recallHits);
  const degree = new Map<number, number>();
  const bump = (id: number) => degree.set(id, (degree.get(id) ?? 0) + 1);

  const links: HoronGraphLink[] = [];
  let relSeq = 1;

  for (const inh of mem.inhibitions ?? []) {
    bump(inh.sensor_concept_id);
    bump(inh.guard_concept_id);
    const sensorLit =
      Boolean(inh.sensor_active) ||
      (recallMap.get(inh.sensor_concept_id)?.score ?? 0) >= 0.35;
    links.push({
      source: inh.sensor_concept_id,
      target: inh.guard_concept_id,
      relation_id: relSeq++,
      status: sensorLit ? "active" : "inactive",
      kind: "inhibition",
    });
  }

  for (const cmp of mem.composes ?? []) {
    bump(cmp.sensor_concept_id);
    bump(cmp.target_concept_id);
    links.push({
      source: cmp.sensor_concept_id,
      target: cmp.target_concept_id,
      relation_id: relSeq++,
      status: "directed",
      kind: "directed",
    });
  }

  // Deduplicate undirected association pairs so readingPaths stays tidy
  const seenAssoc = new Set<string>();
  for (const tr of mem.transitions ?? []) {
    const a = Math.min(tr.from_concept_id, tr.to_concept_id);
    const b = Math.max(tr.from_concept_id, tr.to_concept_id);
    const key = `${a}:${b}`;
    if (seenAssoc.has(key)) continue;
    seenAssoc.add(key);
    bump(a);
    bump(b);
    links.push({
      source: tr.from_concept_id,
      target: tr.to_concept_id,
      relation_id: relSeq++,
      status: null,
      kind: "association",
      weight: tr.weight,
    });
  }

  const nodes: HoronGraphNode[] = (mem.concepts ?? []).map((c) => {
    const hit = recallMap.get(c.id);
    return {
      id: c.id,
      name: c.name,
      display_title: deriveDisplayTitle(c),
      summary: deriveShortSummary(c),
      kind: c.kind,
      role: toRole(c.role),
      is_active: isLitNode(c, recallMap),
      target_id: c.target_id,
      kb_path: c.kb_path || undefined,
      when_to_read: c.when_to_read || null,
      degree: degree.get(c.id) ?? 0,
      tags: c.tags ?? [],
      byte_size: byteLength(c.content),
      recallScore: hit?.score,
    };
  });

  return { nodes, links };
}

export function buildConceptDetail(
  mem: MemoryOverview | null | undefined,
  conceptId: number | null,
  recallHits?: RecallHit[],
): HoronConceptDetail | null {
  if (!mem || conceptId == null) return null;
  const c = mem.concepts.find((x) => x.id === conceptId);
  if (!c) return null;
  const byId = new Map(mem.concepts.map((x) => [x.id, x]));
  const recallMap = buildRecallMap(recallHits);

  const inhibitions: HoronInhibitionDetail[] = [];
  const inhibiting: HoronInhibitionDetail[] = [];
  for (const inh of mem.inhibitions ?? []) {
    const srcC = byId.get(inh.sensor_concept_id);
    const dstC = byId.get(inh.guard_concept_id);
    if (inh.guard_concept_id === c.id) {
      inhibitions.push({
        target_concept_id: inh.guard_concept_id,
        inhibitor_concept_id: inh.sensor_concept_id,
        inhibitor_name: inh.sensor_name,
        inhibitor_title: srcC ? deriveDisplayTitle(srcC) : inh.sensor_name,
        target_name: inh.guard_name,
        target_title: dstC ? deriveDisplayTitle(dstC) : inh.guard_name,
      });
    }
    if (inh.sensor_concept_id === c.id) {
      inhibiting.push({
        target_concept_id: inh.guard_concept_id,
        inhibitor_concept_id: inh.sensor_concept_id,
        inhibitor_name: inh.sensor_name,
        inhibitor_title: srcC ? deriveDisplayTitle(srcC) : inh.sensor_name,
        target_name: inh.guard_name,
        target_title: dstC ? deriveDisplayTitle(dstC) : inh.guard_name,
      });
    }
  }

  const suggested_next: HoronTransitionSuggestion[] = (c.suggested_next ?? []).map((s) => {
    const target = byId.get(s.id);
    return {
      concept_id: s.id,
      concept_name: s.name,
      display_title: target ? deriveDisplayTitle(target) : s.name,
      weight: s.weight,
      when_to_read: target?.when_to_read ?? null,
      role: target ? toRole(target.role) : "plain",
      is_active: target ? isLitNode(target, recallMap) : 0,
    };
  });

  const sensor_hooks: HoronSensorHookDetail[] = c.sensor_hook
    ? [
        {
          id: 1,
          event_type: c.sensor_hook.event_type,
          tool: c.sensor_hook.tool ?? null,
          match_pattern: c.sensor_hook.match_pattern,
          jev_questions: c.sensor_hook.jev_question ? [c.sensor_hook.jev_question] : [],
          jev_threshold: c.sensor_hook.jev_threshold ?? null,
        },
      ]
    : [];

  const tool_guards: HoronToolGuardDetail[] = c.tool_guard
    ? [
        {
          id: 1,
          tool: c.tool_guard.tool,
          args_pattern: c.tool_guard.args_pattern || null,
          action: c.tool_guard.action || "block",
        },
      ]
    : [];

  return {
    id: c.id,
    name: c.name,
    display_title: deriveDisplayTitle(c),
    kind: c.kind,
    target_id: c.target_id,
    content: c.content || null,
    kb_path: c.kb_path || undefined,
    pending_approval: c.pending_approval ?? 0,
    role: toRole(c.role),
    is_active: isLitNode(c, recallMap),
    when_to_read: c.when_to_read || null,
    byte_size: byteLength(c.content),
    tags: c.tags ?? [],
    hit_count: c.hit_count,
    help_count: c.help_count,
    fail_count: c.fail_count,
    block_count: c.block_count,
    recallScore: recallMap.get(c.id)?.score,
    sensor_hooks,
    tool_guards,
    policy_trigger: c.policy_trigger,
    inhibitions,
    inhibiting,
    suggested_next,
  };
}

export function buildNeighborhood(
  mem: MemoryOverview | null | undefined,
  focalId: number | null,
  recallHits?: RecallHit[],
): HoronNeighborhoodData | null {
  if (!mem || focalId == null) return null;
  const focal = buildConceptDetail(mem, focalId, recallHits);
  if (!focal) return null;
  const byId = new Map(mem.concepts.map((x) => [x.id, x]));
  const recallMap = buildRecallMap(recallHits);

  const neighborIds = new Set<number>();
  const internal_links: HoronNeighborhoodData["internal_links"] = [];
  let relId = 1;

  for (const inh of mem.inhibitions ?? []) {
    if (inh.guard_concept_id === focalId || inh.sensor_concept_id === focalId) {
      const otherId =
        inh.guard_concept_id === focalId ? inh.sensor_concept_id : inh.guard_concept_id;
      neighborIds.add(otherId);
      const sensorLit =
        Boolean(inh.sensor_active) ||
        (recallMap.get(inh.sensor_concept_id)?.score ?? 0) >= 0.35;
      internal_links.push({
        source: inh.sensor_concept_id,
        target: inh.guard_concept_id,
        relation_id: relId++,
        relation_name: sensorLit ? "已解除守卫" : "解除守卫",
        status: sensorLit ? "confirmed" : "negated",
        kind: "inhibition",
      });
    }
  }

  const neighbors: HoronNeighborNode[] = [];
  for (const nid of neighborIds) {
    const c = byId.get(nid);
    if (!c) continue;
    neighbors.push({
      id: c.id,
      name: c.name,
      when_to_read: c.when_to_read || null,
      degree: 1,
      byte_size: byteLength(c.content),
      role: toRole(c.role),
      is_active: isLitNode(c, recallMap),
    });
  }

  const incoming: HoronTransitionSuggestion[] = (mem.transitions ?? [])
    .filter((tr) => tr.to_concept_id === focalId && tr.from_concept_id !== focalId)
    .sort((a, b) => b.weight - a.weight)
    .map((tr) => {
      const src = byId.get(tr.from_concept_id);
      return {
        concept_id: tr.from_concept_id,
        concept_name: tr.from_name,
        weight: tr.weight,
        when_to_read: src?.when_to_read ?? null,
        role: src ? toRole(src.role) : "plain",
        is_active: src ? isLitNode(src, recallMap) : 0,
      };
    });

  return { focal, neighbors, internal_links, incoming };
}

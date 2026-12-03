import { quadtree } from "d3-quadtree";
import type { HoronGraphData, HoronGraphLink, HoronGraphNode } from "./adapter";
import { resolveNodeTone, type NodeTone } from "./nodeMeta";

/** Switch non-focused cards to sleek compact pills above this node count or below COMPACT_ZOOM_THRESHOLD. */
export const COMPACT_NODE_THRESHOLD = 28;
export const COMPACT_ZOOM_THRESHOLD = 0.54;

/** Auto-aggregate concepts into target/domain cluster cards above this filtered node count. */
export const CLUSTER_AUTO_THRESHOLD = 48;

/** Hide static co-reading Bezier edges above this count (keep inhibition wires & hover/recall beams). */
export const EDGE_CULL_THRESHOLD = 24;

/** Enable viewport DOM culling above this rendered node count. */
export const VIEWPORT_CULL_THRESHOLD = 40;

export type RoleFilter = "ALL" | "guard" | "sensor" | "trigger" | "recipe" | "principle";
export type DensityMode = "auto" | "flat" | "cluster";

export interface GraphFilterState {
  target: string; // "ALL" | "GLOBAL" | specific target_id
  role: RoleFilter;
  clusterKey: string | null; // drilled-in cluster key
  recallOnly: boolean;
}

export interface ClusterMeta {
  key: string;
  label: string;
  subtitle: string;
  tone: NodeTone;
  targetId?: string | null;
}

export interface HoronClusterNode {
  key: string;
  label: string;
  subtitle: string;
  tone: NodeTone;
  targetId?: string | null;
  count: number;
  counts: { guard: number; sensor: number; recipe: number; principle: number };
  litCount: number;
  topRecallScore?: number;
  sampleNames: string[];
  memberIds: number[];
}

export interface HoronClusterLink {
  sourceKey: string;
  targetKey: string;
  weight: number;
  inhibitionCount: number;
  assocCount: number;
  hasActive: boolean;
}

export interface HoronClusterGraph {
  clusters: HoronClusterNode[];
  links: HoronClusterLink[];
}

export function matchesRoleFilter(node: HoronGraphNode, role: RoleFilter): boolean {
  if (role === "ALL") return true;
  if (role === "guard") return node.role === "guard";
  if (role === "sensor") return node.role === "sensor";
  if (role === "trigger") return node.role === "trigger";
  if (role === "recipe") return node.kind === "recipe";
  // "principle" covers scientific principles & failure diagnostics
  return node.role === "plain" && node.kind !== "recipe";
}

export function assignClusterMeta(node: HoronGraphNode): ClusterMeta {
  if (node.target_id) {
    return {
      key: `target:${node.target_id}`,
      label: `靶点 ${node.target_id}`,
      subtitle: `${node.target_id} 专属经验、护栏与诊断`,
      tone: resolveNodeTone(node.role, node.kind),
      targetId: node.target_id,
    };
  }
  if (node.role === "trigger") {
    return {
      key: "domain:trigger",
      label: "RSI 策略反射回路",
      subtitle: "生理信号触发动态配比与研究议程",
      tone: "trigger",
    };
  }
  if (node.role === "guard" || node.role === "sensor" || node.kind === "guardrail") {
    return {
      key: "domain:guardrail",
      label: "通用工程护栏",
      subtitle: "跨靶点前置守卫与传感器回路",
      tone: "guard",
    };
  }
  if (node.kind === "recipe") {
    return {
      key: "domain:recipe",
      label: "通用精修配方",
      subtitle: "Partial Diffusion 与局部 CDR 演化配方",
      tone: "recipe",
    };
  }
  if (node.kind === "failure_sig") {
    return {
      key: "domain:failure_sig",
      label: "故障诊断图谱",
      subtitle: "低分与失败模式诊断经验",
      tone: "diag",
    };
  }
  return {
    key: "domain:principle",
    label: "通用科研原则",
    subtitle: "收敛判据、统计与探索方法论",
    tone: "principle",
  };
}

export function extractTargetOptions(nodes: HoronGraphNode[]): string[] {
  const set = new Set<string>();
  for (const n of nodes) {
    if (n.target_id) set.add(n.target_id);
  }
  return [...set].sort((a, b) => a.localeCompare(b));
}

function linkEndpointId(ep: number | HoronGraphNode): number {
  return typeof ep === "object" ? ep.id : ep;
}

/**
 * Filter full HoronGraphData by target scope, role filter, drilled-in cluster,
 * and optional SAG2-JEV recall 1-hop subgraph extraction.
 */
export function filterGraph(
  data: HoronGraphData,
  filters: GraphFilterState,
): HoronGraphData {
  let nodes = data.nodes;

  if (filters.target === "GLOBAL") {
    nodes = nodes.filter((n) => !n.target_id);
  } else if (filters.target !== "ALL") {
    nodes = nodes.filter((n) => n.target_id === filters.target);
  }

  if (filters.role !== "ALL") {
    nodes = nodes.filter((n) => matchesRoleFilter(n, filters.role));
  }

  if (filters.clusterKey) {
    nodes = nodes.filter((n) => assignClusterMeta(n).key === filters.clusterKey);
  }

  if (filters.recallOnly) {
    const scored = nodes
      .filter((n) => n.is_active || (n.recallScore ?? 0) >= 0.35)
      .sort((a, b) => (b.recallScore ?? 0) - (a.recallScore ?? 0));
    const seedIds = new Set<number>(
      (scored.length > 0 ? scored : [...nodes].sort((a, b) => (b.recallScore ?? 0) - (a.recallScore ?? 0)).slice(0, 5))
        .slice(0, 8)
        .map((n) => n.id),
    );
    // Include 1-hop inhibition circuits and highest-weight co-reading neighbors (capped to keep subgraph crisp)
    const keepIds = new Set<number>(seedIds);
    const candidateLinks = data.links
      .filter((l) => {
        const s = linkEndpointId(l.source);
        const t = linkEndpointId(l.target);
        return seedIds.has(s) || seedIds.has(t);
      })
      .sort((a, b) => {
        const aScore = (a.kind === "inhibition" ? 100 : 0) + (a.weight ?? 1);
        const bScore = (b.kind === "inhibition" ? 100 : 0) + (b.weight ?? 1);
        return bScore - aScore;
      });

    const MAX_SUBGRAPH = 16;
    for (const l of candidateLinks) {
      if (keepIds.size >= MAX_SUBGRAPH && l.kind !== "inhibition") break;
      keepIds.add(linkEndpointId(l.source));
      keepIds.add(linkEndpointId(l.target));
    }
    nodes = nodes.filter((n) => keepIds.has(n.id));
  }

  const allowed = new Set(nodes.map((n) => n.id));
  const links: HoronGraphLink[] = data.links.filter(
    (l) => allowed.has(linkEndpointId(l.source)) && allowed.has(linkEndpointId(l.target)),
  );

  return { nodes, links };
}

/**
 * Aggregates concepts into target/domain cluster summary cards and weighted
 * inter-cluster Bezier bundles for 50..500+ node scalability.
 */
export function buildClusterGraph(data: HoronGraphData): HoronClusterGraph {
  const clusterMap = new Map<string, HoronClusterNode>();
  const nodeCluster = new Map<number, string>();

  for (const n of data.nodes) {
    const meta = assignClusterMeta(n);
    nodeCluster.set(n.id, meta.key);
    let slot = clusterMap.get(meta.key);
    if (!slot) {
      slot = {
        key: meta.key,
        label: meta.label,
        subtitle: meta.subtitle,
        tone: meta.tone,
        targetId: meta.targetId,
        count: 0,
        counts: { guard: 0, sensor: 0, recipe: 0, principle: 0 },
        litCount: 0,
        topRecallScore: undefined,
        sampleNames: [],
        memberIds: [],
      };
      clusterMap.set(meta.key, slot);
    }
    slot.count += 1;
    slot.memberIds.push(n.id);
    if (n.role === "guard") slot.counts.guard += 1;
    else if (n.role === "sensor") slot.counts.sensor += 1;
    else if (n.kind === "recipe") slot.counts.recipe += 1;
    else slot.counts.principle += 1;

    if (n.is_active) slot.litCount += 1;
    if (n.recallScore != null && (slot.topRecallScore == null || n.recallScore > slot.topRecallScore)) {
      slot.topRecallScore = n.recallScore;
    }
    if (slot.sampleNames.length < 3) {
      slot.sampleNames.push(n.name);
    }
  }

  // Pick dominant semantic tone for target clusters based on highest member role share
  for (const c of clusterMap.values()) {
    if (c.targetId) {
      if (c.counts.guard > 0 && c.counts.guard >= c.counts.recipe) c.tone = "guard";
      else if (c.counts.recipe >= c.counts.principle) c.tone = "recipe";
      else c.tone = "principle";
    }
  }

  const edgeMap = new Map<string, HoronClusterLink>();
  for (const l of data.links) {
    const sKey = nodeCluster.get(linkEndpointId(l.source));
    const tKey = nodeCluster.get(linkEndpointId(l.target));
    if (!sKey || !tKey || sKey === tKey) continue;
    const [a, b] = sKey < tKey ? [sKey, tKey] : [tKey, sKey];
    const pairKey = `${a}||${b}`;
    let slot = edgeMap.get(pairKey);
    if (!slot) {
      slot = {
        sourceKey: a,
        targetKey: b,
        weight: 0,
        inhibitionCount: 0,
        assocCount: 0,
        hasActive: false,
      };
      edgeMap.set(pairKey, slot);
    }
    slot.weight += l.weight ?? 1;
    if (l.kind === "inhibition") slot.inhibitionCount += 1;
    else slot.assocCount += 1;
    if (l.status === "active") slot.hasActive = true;
  }

  const clusters = [...clusterMap.values()].sort(
    (a, b) => b.litCount - a.litCount || b.count - a.count || a.label.localeCompare(b.label),
  );
  const links = [...edgeMap.values()].sort((a, b) => b.weight - a.weight);

  return { clusters, links };
}

export interface RectNodeLike {
  x?: number;
  y?: number;
  fx?: number | null;
  fy?: number | null;
}

/**
 * Spatial O(N log N) rectangle collision resolution backed by d3-quadtree.
 * Keeps card footprints strictly disjoint even at 120–500+ nodes.
 */
export function resolveRectCollisionsQuadtree<T extends RectNodeLike>(
  nodes: T[],
  getDim: (node: T) => { w: number; h: number },
  padX: number,
  padY: number,
  iterations = 4,
): void {
  const n = nodes.length;
  if (n <= 1) return;

  const dims = nodes.map(getDim);
  let maxHalfW = 0;
  let maxHalfH = 0;
  for (let i = 0; i < n; i++) {
    const hw = dims[i].w / 2;
    const hh = dims[i].h / 2;
    if (hw > maxHalfW) maxHalfW = hw;
    if (hh > maxHalfH) maxHalfH = hh;
  }

  interface IndexedNode {
    idx: number;
    node: T;
    hw: number;
    hh: number;
  }

  const wrapped: IndexedNode[] = nodes.map((node, idx) => ({
    idx,
    node,
    hw: dims[idx].w / 2,
    hh: dims[idx].h / 2,
  }));

  for (let iter = 0; iter < iterations; iter++) {
    let anyMoved = false;
    const tree = quadtree<IndexedNode>()
      .x((d) => d.node.x ?? 0)
      .y((d) => d.node.y ?? 0)
      .addAll(wrapped);

    for (let i = 0; i < n; i++) {
      const a = wrapped[i];
      let ax = a.node.x ?? 0;
      let ay = a.node.y ?? 0;
      const searchX = a.hw + maxHalfW + padX + 48;
      const searchY = a.hh + maxHalfH + padY + 48;
      const qx0 = ax - searchX;
      const qy0 = ay - searchY;
      const qx1 = ax + searchX;
      const qy1 = ay + searchY;

      tree.visit((quad, x0, y0, x1, y1) => {
        // Prune quadtree branch if disjoint from search AABB
        if (x0 > qx1 || x1 < qx0 || y0 > qy1 || y1 < qy0) return true;
        if (!("length" in quad)) {
          let leaf: typeof quad | undefined = quad;
          while (leaf) {
            const b = leaf.data;
            if (b && b.idx > a.idx) {
              const bx = b.node.x ?? 0;
              const by = b.node.y ?? 0;
              const dx = bx - ax;
              const dy = by - ay;
              const minX = a.hw + b.hw + padX;
              const minY = a.hh + b.hh + padY;
              const ox = minX - Math.abs(dx);
              const oy = minY - Math.abs(dy);
              if (ox > 0 && oy > 0) {
                anyMoved = true;
                const aFixX = a.node.fx != null;
                const bFixX = b.node.fx != null;
                const aFixY = a.node.fy != null;
                const bFixY = b.node.fy != null;
                if (ox < oy) {
                  const dir = dx === 0 ? ((a.idx + b.idx) % 2 === 0 ? 1 : -1) : dx > 0 ? 1 : -1;
                  if (aFixX && !bFixX) b.node.x = bx + ox * dir;
                  else if (bFixX && !aFixX) a.node.x = ax - ox * dir;
                  else if (!aFixX && !bFixX) {
                    const step = ox * 0.5 * dir;
                    a.node.x = ax - step;
                    b.node.x = bx + step;
                  }
                  ax = a.node.x ?? ax;
                } else {
                  const dir = dy === 0 ? ((a.idx + b.idx) % 2 === 0 ? 1 : -1) : dy > 0 ? 1 : -1;
                  if (aFixY && !bFixY) b.node.y = by + oy * dir;
                  else if (bFixY && !aFixY) a.node.y = ay - oy * dir;
                  else if (!aFixY && !bFixY) {
                    const step = oy * 0.5 * dir;
                    a.node.y = ay - step;
                    b.node.y = by + step;
                  }
                  ay = a.node.y ?? ay;
                }
              }
            }
            leaf = leaf.next;
          }
        }
        return false;
      });
    }
    if (!anyMoved) break;
  }
}

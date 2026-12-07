import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { HoronGraphData, HoronGraphNode } from "./adapter";
import { resolveNodeRoleLabel } from "./nodeMeta";

interface Props {
  data: HoronGraphData;
  dark: boolean;
  selectedId: number | null;
  focusRequestId?: number | null;
  hasRecall: boolean;
  inspectorOpen: boolean;
  inspectorWidth: number;
  onToggleInspector?: () => void;
  onNodeFocus?: (id: number) => void;
  onClearSelection?: () => void;
  onOpenWiki?: (path: string) => void;
}

interface PosState {
  x: number;
  y: number;
  vx: number;
  vy: number;
  phase: number;
  pinned?: boolean;
}

interface KbSatellite {
  ref: string;
  title: string;
  x: number;
  y: number;
  tx: number;
  ty: number;
  vx: number;
  vy: number;
  alpha: number;
  phase: number;
}

interface FocusLayout {
  centerId: number;
  leftIds: number[];
  leftKind: "circuit" | "assoc" | "tag";
  rightIds: number[];
  orbitTargets: Map<number, { tx: number; ty: number; role: "center" | "left" | "right" }>;
  kbSatellites: KbSatellite[];
}

interface TooltipState {
  x: number;
  y: number;
  title: string;
  meta: string;
  body: string;
  isKb?: boolean;
}

const HUES_LIGHT: { dot: [number, number, number]; label: string }[] = [
  { dot: [217, 119, 87], label: "#9c472b" },  // Terracotta
  { dot: [74, 120, 160], label: "#2e5478" },  // Slate
  { dot: [63, 125, 88], label: "#2b5e40" },   // Sage
  { dot: [146, 88, 140], label: "#6f3e66" },  // Plum
  { dot: [190, 144, 56], label: "#7a560c" },  // Ochre
  { dot: [115, 102, 184], label: "#4e3f91" }, // Lavender / Trigger
  { dot: [80, 134, 132], label: "#335f5d" },  // Teal
  { dot: [184, 75, 75], label: "#8e3434" },   // Coral
];

const HUES_DARK: { dot: [number, number, number]; label: string }[] = [
  { dot: [232, 138, 106], label: "#f4b29c" },
  { dot: [107, 156, 199], label: "#a6cce8" },
  { dot: [95, 168, 118], label: "#9fd6b1" },
  { dot: [214, 160, 204], label: "#e2b8da" },
  { dot: [230, 190, 110], label: "#ecca8c" },
  { dot: [165, 154, 240], label: "#c8bff8" },
  { dot: [130, 190, 186], label: "#a6d4d0" },
  { dot: [226, 116, 124], label: "#f0a6ab" },
];

const CANVAS_FONT =
  '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", sans-serif';
const MONO_FONT = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';

function linkEndId(ep: number | HoronGraphNode): number {
  return typeof ep === "object" ? ep.id : ep;
}

function isBootOrLit(n: HoronGraphNode): boolean {
  return (
    Boolean(n.is_active) ||
    (n.recallScore != null && n.recallScore >= 0.35) ||
    (n.tags ?? []).includes("boot")
  );
}

function distributeArcAngles(
  count: number,
  centerAngle: number,
  maxSpan: number,
  stepAngle: number,
): number[] {
  if (count <= 0) return [];
  if (count === 1) return [centerAngle];
  const span = Math.min(maxSpan, (count - 1) * stepAngle);
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const ratio = i / (count - 1) - 0.5;
    out.push(centerAngle + ratio * span);
  }
  return out;
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  angle: number,
  size: number,
  color: string,
) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-size * 1.45, -size * 0.72);
  ctx.lineTo(-size * 1.15, 0);
  ctx.lineTo(-size * 1.45, size * 0.72);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

function drawInhibitCap(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  angle: number,
  size: number,
  color: string,
) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.beginPath();
  ctx.moveTo(0, -size * 0.95);
  ctx.lineTo(0, size * 0.95);
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1.8, size * 0.36);
  ctx.lineCap = "round";
  ctx.stroke();
  ctx.restore();
}

function roleColorIndex(
  node: HoronGraphNode,
  primaryTag: string | undefined,
  tagHueIdx: Map<string, number>,
): number {
  if (node.role === "guard") return 4; // Warm Ochre
  if (node.role === "trigger") return 5; // Lavender/Indigo
  if (node.role === "sensor") return 1; // Slate Sky
  if (node.kind === "recipe") return 2; // Sage
  if (node.kind === "failure_sig") return 7; // Coral
  if (primaryTag && tagHueIdx.has(primaryTag)) return (tagHueIdx.get(primaryTag) ?? 0) % 8;
  return 0;
}

export default function GalaxyView({
  data,
  dark,
  selectedId,
  focusRequestId,
  hasRecall,
  inspectorOpen,
  inspectorWidth,
  onToggleInspector,
  onNodeFocus,
  onClearSelection,
  onOpenWiki,
}: Props) {
  const stageRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const posMapRef = useRef<Map<number, PosState>>(new Map());
  const camRef = useRef<{
    x: number;
    y: number;
    k: number;
    targetX: number | null;
    targetY: number | null;
    targetK: number | null;
  }>({ x: 0, y: 0, k: 1, targetX: null, targetY: null, targetK: null });

  const hoveredIdRef = useRef<number | null>(null);
  const hoveredSatRef = useRef<string | null>(null);
  const focusLayoutRef = useRef<FocusLayout | null>(null);
  const focusBlendRef = useRef<number>(0);

  const [focusedId, setFocusedId] = useState<number | null>(null);
  const [trail, setTrail] = useState<number[]>([]);
  const [showTagLinks, setShowTagLinks] = useState(true);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);

  const focusedIdRef = useRef<number | null>(null);
  const showTagLinksRef = useRef<boolean>(true);
  const darkRef = useRef<boolean>(dark);
  const selectedIdRef = useRef<number | null>(selectedId);
  const hasRecallRef = useRef<boolean>(hasRecall);
  const inspectorOpenRef = useRef<boolean>(inspectorOpen);
  const inspectorWidthRef = useRef<number>(inspectorWidth);

  focusedIdRef.current = focusedId;
  showTagLinksRef.current = showTagLinks;
  darkRef.current = dark;
  selectedIdRef.current = selectedId;
  hasRecallRef.current = hasRecall;
  inspectorOpenRef.current = inspectorOpen;
  inspectorWidthRef.current = inspectorWidth;

  const nodeMap = useMemo(() => new Map(data.nodes.map((n) => [n.id, n])), [data.nodes]);

  // Split links cleanly into co-read associative wires vs Horon circuit wires (compose / inhibit)
  const { assocLinks, circuitLinks } = useMemo(() => {
    const assoc: { source: number; target: number; weight: number }[] = [];
    const circuit: { source: number; target: number; kind: "inhibit" | "compose"; status: string | null }[] = [];
    for (const l of data.links) {
      const s = linkEndId(l.source);
      const t = linkEndId(l.target);
      if (l.kind === "inhibition") {
        circuit.push({ source: s, target: t, kind: "inhibit", status: l.status });
      } else if (l.kind === "directed") {
        circuit.push({ source: s, target: t, kind: "compose", status: l.status });
      } else {
        assoc.push({ source: s, target: t, weight: l.weight ?? 1 });
      }
    }
    return { assocLinks: assoc, circuitLinks: circuit };
  }, [data.links]);

  // Build tag-constellation spokes
  const constellation = useMemo(() => {
    const tagCounts = new Map<string, number>();
    for (const n of data.nodes) {
      for (const t of n.tags ?? []) {
        if (t === "boot") continue;
        tagCounts.set(t, (tagCounts.get(t) ?? 0) + 1);
      }
    }
    const sortedTags = Array.from(tagCounts.entries()).sort(
      (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
    );
    const tagHueIdx = new Map<string, number>();
    sortedTags.forEach(([t], idx) => tagHueIdx.set(t, idx));

    const primaryTagOf = new Map<number, string>();
    const grouped = new Map<string, number[]>();
    for (const n of data.nodes) {
      const pool = (n.tags ?? []).filter((t) => t !== "boot");
      if (pool.length === 0) continue;
      pool.sort((a, b) => (tagCounts.get(b) ?? 0) - (tagCounts.get(a) ?? 0) || a.localeCompare(b));
      const pTag = pool[0];
      primaryTagOf.set(n.id, pTag);
      const arr = grouped.get(pTag) ?? [];
      arr.push(n.id);
      grouped.set(pTag, arr);
    }

    const spokes: { source: number; target: number; tag: string }[] = [];
    for (const [tag, cids] of grouped.entries()) {
      if (cids.length < 2) continue;
      const hub = cids[0];
      for (let i = 1; i < cids.length; i++) {
        spokes.push({ source: cids[i], target: hub, tag });
      }
    }
    return { tagHueIdx, primaryTagOf, spokes };
  }, [data.nodes]);

  const dataRef = useRef({ nodes: data.nodes, assocLinks, circuitLinks, constellation, nodeMap });
  dataRef.current = { nodes: data.nodes, assocLinks, circuitLinks, constellation, nodeMap };

  const computeFocusLayout = useCallback((cid: number): FocusLayout | null => {
    const { nodes, assocLinks: links, circuitLinks: circuits, nodeMap: nm } = dataRef.current;
    const node = nm.get(cid);
    if (!node) return null;

    const incomingCircuit = circuits.filter((e) => e.target === cid);
    const incomingLinks = links.filter((l) => l.target === cid);
    let leftIds: number[] = [];
    let leftKind: "circuit" | "assoc" | "tag" = "assoc";

    if (incomingCircuit.length || incomingLinks.length) {
      for (const e of incomingCircuit) {
        if (e.source !== cid && !leftIds.includes(e.source) && nm.has(e.source)) leftIds.push(e.source);
      }
      for (const l of incomingLinks) {
        if (l.source !== cid && !leftIds.includes(l.source) && nm.has(l.source)) leftIds.push(l.source);
      }
      leftKind = incomingCircuit.length && !incomingLinks.length ? "circuit" : "assoc";
      leftIds = leftIds.slice(0, 6);
    } else {
      leftKind = "tag";
      const myTags = new Set((node.tags ?? []).filter((t) => t !== "boot"));
      leftIds = nodes
        .filter((x) => x.id !== cid && (x.tags ?? []).some((t) => myTags.has(t)))
        .slice(0, 5)
        .map((x) => x.id);
    }
    const leftSet = new Set(leftIds);

    const outgoingCircuit = circuits.filter((e) => e.source === cid);
    const outgoingLinks = links.filter((l) => l.source === cid);
    const rightIds: number[] = [];
    for (const e of outgoingCircuit) {
      if (e.target !== cid && !leftSet.has(e.target) && !rightIds.includes(e.target) && nm.has(e.target)) {
        rightIds.push(e.target);
      }
    }
    for (const l of outgoingLinks) {
      if (l.target !== cid && !leftSet.has(l.target) && !rightIds.includes(l.target) && nm.has(l.target)) {
        rightIds.push(l.target);
      }
    }
    const cappedRight = rightIds.slice(0, 6);

    const kbRefs: string[] = [];
    if (node.kb_path) kbRefs.push(node.kb_path);

    const orbitTargets = new Map<number, { tx: number; ty: number; role: "center" | "left" | "right" }>();
    orbitTargets.set(cid, { tx: 0, ty: 0, role: "center" });

    const leftRadius = 180;
    const leftAngles = distributeArcAngles(leftIds.length, Math.PI, 1.65, 0.48);
    leftIds.forEach((id, idx) => {
      const ang = leftAngles[idx];
      orbitTargets.set(id, { tx: Math.cos(ang) * leftRadius, ty: Math.sin(ang) * leftRadius, role: "left" });
    });

    const rightRadius = 184;
    let rightAngles: number[] = [];
    let kbAngles: number[] = [];
    if (cappedRight.length && kbRefs.length) {
      rightAngles = distributeArcAngles(cappedRight.length, -0.52, 0.96, 0.42);
      kbAngles = distributeArcAngles(kbRefs.length, 0.56, 0.85, 0.42);
    } else if (cappedRight.length) {
      rightAngles = distributeArcAngles(cappedRight.length, 0, 1.65, 0.48);
    } else if (kbRefs.length) {
      kbAngles = distributeArcAngles(kbRefs.length, 0, 1.4, 0.44);
    }

    cappedRight.forEach((id, idx) => {
      const ang = rightAngles[idx];
      orbitTargets.set(id, { tx: Math.cos(ang) * rightRadius, ty: Math.sin(ang) * rightRadius, role: "right" });
    });

    const focalPos = posMapRef.current.get(cid) ?? { x: 0, y: 0 };
    const kbRadius = 206;
    const kbSatellites: KbSatellite[] = kbRefs.map((ref, idx) => {
      const ang = kbAngles[idx] ?? 0;
      const title = ref.split("/").pop()?.replace(/\.md$/i, "") ?? ref;
      return {
        ref,
        title,
        x: focalPos.x,
        y: focalPos.y,
        tx: Math.cos(ang) * kbRadius,
        ty: Math.sin(ang) * kbRadius,
        vx: 0,
        vy: 0,
        alpha: 0.05,
        phase: idx * 1.4 + 0.7,
      };
    });

    return {
      centerId: cid,
      leftIds,
      leftKind,
      rightIds: cappedRight,
      orbitTargets,
      kbSatellites,
    };
  }, []);

  const runForceTick = useCallback((tSec: number, warmup: boolean) => {
    const { nodes, assocLinks: links, circuitLinks: circuits, constellation: cm } = dataRef.current;
    const posMap = posMapRef.current;
    const fl = focusLayoutRef.current;
    const isFocused = focusedIdRef.current != null && fl != null;

    if (isFocused && fl) {
      const orbitIds: number[] = [];
      for (const n of nodes) {
        const p = posMap.get(n.id);
        if (!p) continue;
        const target = fl.orbitTargets.get(n.id);
        if (target) {
          orbitIds.push(n.id);
          if (p.pinned) continue;
          const floatX = target.role === "center" ? 0 : Math.cos(tSec * 0.65 + p.phase) * 1.4;
          const floatY = target.role === "center" ? 0 : Math.sin(tSec * 0.58 + p.phase * 1.2) * 1.4;
          const kPull = target.role === "center" ? 0.16 : 0.12;
          p.vx = (p.vx + (target.tx + floatX - p.x) * kPull) * 0.72;
          p.vy = (p.vy + (target.ty + floatY - p.y) * kPull) * 0.72;
          p.x += p.vx;
          p.y += p.vy;
        } else {
          if (p.pinned) continue;
          const dist = Math.hypot(p.x, p.y) || 1;
          let pushX = 0;
          let pushY = 0;
          if (dist < 295) {
            const push = (295 - dist) * 0.045;
            pushX = (p.x / dist) * push;
            pushY = (p.y / dist) * push;
          }
          const driftX = Math.cos(tSec * 0.45 + p.phase) * 0.035;
          const driftY = Math.sin(tSec * 0.4 + p.phase * 1.3) * 0.035;
          p.vx = (p.vx + pushX - p.x * 0.0025 + driftX) * 0.8;
          p.vy = (p.vy + pushY - p.y * 0.0025 + driftY) * 0.8;
          p.x += p.vx;
          p.y += p.vy;
        }
      }

      for (let i = 0; i < orbitIds.length; i++) {
        for (let j = i + 1; j < orbitIds.length; j++) {
          const p1 = posMap.get(orbitIds[i]);
          const p2 = posMap.get(orbitIds[j]);
          if (!p1 || !p2) continue;
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const d = Math.hypot(dx, dy) || 1;
          if (d < 86) {
            const push = (86 - d) * 0.08;
            if (!p1.pinned) {
              p1.x -= (dx / d) * push;
              p1.y -= (dy / d) * push;
            }
            if (!p2.pinned) {
              p2.x += (dx / d) * push;
              p2.y += (dy / d) * push;
            }
          }
        }
      }

      for (const sat of fl.kbSatellites) {
        const floatX = Math.cos(tSec * 0.72 + sat.phase) * 1.3;
        const floatY = Math.sin(tSec * 0.65 + sat.phase * 1.1) * 1.3;
        sat.vx = (sat.vx + (sat.tx + floatX - sat.x) * 0.14) * 0.72;
        sat.vy = (sat.vy + (sat.ty + floatY - sat.y) * 0.14) * 0.72;
        sat.x += sat.vx;
        sat.y += sat.vy;
        sat.alpha = Math.min(1, sat.alpha + (1 - sat.alpha) * 0.18);
      }
      return;
    }

    // Overview Living Constellation physics
    for (let i = 0; i < nodes.length; i++) {
      const pi = posMap.get(nodes[i].id);
      if (!pi) continue;
      for (let j = i + 1; j < nodes.length; j++) {
        const pj = posMap.get(nodes[j].id);
        if (!pj) continue;
        let dx = pj.x - pi.x;
        let dy = pj.y - pi.y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 4) {
          dx = 2;
          dy = 0;
          d2 = 4;
        }
        const d = Math.sqrt(d2);
        let f = 8800 / d2;
        if (d < 138) f += (138 - d) * 0.16;
        const fx = (dx / d) * f;
        const fy = (dy / d) * f;
        pi.vx -= fx;
        pi.vy -= fy;
        pj.vx += fx;
        pj.vy += fy;
      }
    }

    for (const l of links) {
      const p1 = posMap.get(l.source);
      const p2 = posMap.get(l.target);
      if (!p1 || !p2) continue;
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const d = Math.max(1, Math.hypot(dx, dy));
      const f = (d - 164) * 0.02;
      p1.vx += (dx / d) * f;
      p1.vy += (dy / d) * f;
      p2.vx -= (dx / d) * f;
      p2.vy -= (dy / d) * f;
    }

    for (const ce of circuits) {
      const p1 = posMap.get(ce.source);
      const p2 = posMap.get(ce.target);
      if (!p1 || !p2) continue;
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const d = Math.max(1, Math.hypot(dx, dy));
      const f = (d - 142) * 0.03;
      p1.vx += (dx / d) * f;
      p1.vy += (dy / d) * f;
      p2.vx -= (dx / d) * f;
      p2.vy -= (dy / d) * f;
    }

    for (const sp of cm.spokes) {
      const p1 = posMap.get(sp.source);
      const p2 = posMap.get(sp.target);
      if (!p1 || !p2) continue;
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const d = Math.max(1, Math.hypot(dx, dy));
      const f = (d - 188) * 0.008;
      p1.vx += (dx / d) * f;
      p1.vy += (dy / d) * f;
      p2.vx -= (dx / d) * f;
      p2.vy -= (dy / d) * f;
    }

    for (const n of nodes) {
      const p = posMap.get(n.id);
      if (!p || p.pinned) continue;
      const driftX = warmup ? 0 : Math.cos(tSec * 0.55 + p.phase) * 0.048;
      const driftY = warmup ? 0 : Math.sin(tSec * 0.48 + p.phase * 1.3) * 0.048;
      // Gently elliptical center pull so constellation utilizes 16:9 canvas cleanly with spacious label clearance
      p.vx = (p.vx - p.x * 0.0062 + driftX) * 0.82;
      p.vy = (p.vy - p.y * 0.0115 + driftY) * 0.82;
      p.x += p.vx;
      p.y += p.vy;
    }
  }, []);

  const seedPositions = useCallback(
    (forceReset: boolean) => {
      const { nodes } = dataRef.current;
      const posMap = posMapRef.current;
      if (forceReset) posMap.clear();
      let added = false;
      const nLen = Math.max(1, nodes.length);
      nodes.forEach((n, idx) => {
        if (posMap.has(n.id)) return;
        added = true;
        const angle = (2 * Math.PI * idx) / nLen - Math.PI / 2;
        const r = n.role === "guard" || n.role === "trigger" ? 135 : isBootOrLit(n) ? 110 : 190;
        posMap.set(n.id, {
          x: Math.cos(angle) * r,
          y: Math.sin(angle) * r,
          vx: 0,
          vy: 0,
          phase: (n.id * 1.37) % (Math.PI * 2),
        });
      });
      if (forceReset || added) {
        for (let k = 0; k < 56; k++) {
          runForceTick(0, true);
        }
      }
    },
    [runForceTick],
  );

  const fitCamera = useCallback((immediate: boolean) => {
    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas) return;
    const rect = stage ? stage.getBoundingClientRect() : canvas.getBoundingClientRect();
    const w = rect.width > 10 ? rect.width : 820;
    const h = rect.height > 10 ? rect.height : 560;
    const fl = focusLayoutRef.current;
    const cam = camRef.current;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    if (focusedIdRef.current != null && fl) {
      minX = -70;
      maxX = 70;
      minY = -75;
      maxY = 75;
      fl.orbitTargets.forEach((t) => {
        if (t.tx < minX) minX = t.tx;
        if (t.tx > maxX) maxX = t.tx;
        if (t.ty < minY) minY = t.ty;
        if (t.ty > maxY) maxY = t.ty;
      });
      fl.kbSatellites.forEach((s) => {
        if (s.tx < minX) minX = s.tx;
        if (s.tx > maxX) maxX = s.tx;
        if (s.ty < minY) minY = s.ty;
        if (s.ty > maxY) maxY = s.ty;
      });
      const rightReserve = inspectorOpenRef.current ? Math.min(inspectorWidthRef.current + 12, w * 0.44) : 0;
      const effW = Math.max(280, w - rightReserve);
      const spanX = Math.max(260, maxX - minX + 215);
      const spanY = Math.max(230, maxY - minY + 175);
      const targetK = Math.max(0.55, Math.min(1.18, Math.min(effW / spanX, h / spanY)));
      // Shift camera target slightly right so focal center sits centered in the visible left canvas area
      const shiftWorldX = rightReserve / (2 * targetK);
      const targetX = (minX + maxX) / 2 + shiftWorldX;
      const targetY = (minY + maxY) / 2 - 4;
      if (immediate) {
        cam.x = targetX;
        cam.y = targetY;
        cam.k = targetK;
        cam.targetX = null;
        cam.targetY = null;
        cam.targetK = null;
      } else {
        cam.targetX = targetX;
        cam.targetY = targetY;
        cam.targetK = targetK;
      }
      return;
    }

    const { nodes } = dataRef.current;
    for (const n of nodes) {
      const p = posMapRef.current.get(n.id);
      if (!p) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    if (!Number.isFinite(minX)) return;
    const rightReserve = inspectorOpenRef.current ? Math.min(inspectorWidthRef.current + 12, w * 0.44) : 0;
    const effW = Math.max(300, w - rightReserve);
    const spanX = Math.max(260, maxX - minX + 210);
    const spanY = Math.max(220, maxY - minY + 175);
    const targetK = Math.max(0.45, Math.min(1.22, Math.min(effW / spanX, h / spanY)));
    const shiftWorldX = rightReserve / (2 * targetK);
    const targetX = (minX + maxX) / 2 + shiftWorldX;
    const targetY = (minY + maxY) / 2;
    if (immediate) {
      cam.x = targetX;
      cam.y = targetY;
      cam.k = targetK;
      cam.targetX = null;
      cam.targetY = null;
      cam.targetK = null;
    } else {
      cam.targetX = targetX;
      cam.targetY = targetY;
      cam.targetK = targetK;
    }
  }, []);

  const enterFocus = useCallback(
    (cid: number, pushTrail = true) => {
      if (!dataRef.current.nodeMap.has(cid)) return;
      focusedIdRef.current = cid;
      focusLayoutRef.current = computeFocusLayout(cid);
      setFocusedId(cid);
      if (pushTrail) {
        setTrail((prev) => {
          const idx = prev.indexOf(cid);
          if (idx >= 0) return prev.slice(0, idx + 1);
          return [...prev, cid].slice(-6);
        });
      }
      onNodeFocus?.(cid);
      fitCamera(false);
    },
    [computeFocusLayout, fitCamera, onNodeFocus],
  );

  const exitFocus = useCallback(() => {
    focusedIdRef.current = null;
    focusLayoutRef.current = null;
    setFocusedId(null);
    setTrail([]);
    onClearSelection?.();
    fitCamera(false);
  }, [fitCamera, onClearSelection]);

  // React to external focus requests (e.g. clicking a SAG2-JEV recall hit or sidebar link)
  useEffect(() => {
    if (focusRequestId != null && dataRef.current.nodeMap.has(focusRequestId)) {
      enterFocus(focusRequestId, true);
    }
  }, [focusRequestId, enterFocus]);

  // Re-fit smoothly whenever inspector drawer opens/closes
  useEffect(() => {
    fitCamera(false);
  }, [inspectorOpen, inspectorWidth, fitCamera]);

  // Seed & fit on topology updates
  const nodeIdsKey = useMemo(() => data.nodes.map((n) => n.id).join(","), [data.nodes]);
  useEffect(() => {
    seedPositions(false);
    if (focusedIdRef.current != null && !dataRef.current.nodeMap.has(focusedIdRef.current)) {
      focusedIdRef.current = null;
      focusLayoutRef.current = null;
      setFocusedId(null);
      setTrail([]);
    }
    const raf = requestAnimationFrame(() => fitCamera(true));
    return () => cancelAnimationFrame(raf);
  }, [nodeIdsKey, seedPositions, fitCamera]);

  // Esc key exits focal orbit
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key !== "Escape") return;
      const tag = ((document.activeElement as HTMLElement | null)?.tagName ?? "").toUpperCase();
      if (tag === "INPUT" || tag === "TEXTAREA") return;
      if (focusedIdRef.current != null) exitFocus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [exitFocus]);

  // Main 60fps Canvas physics & drawing loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return; // Safe no-op in jsdom tests

    let rafId = 0;

    const draw = (tsMs: number) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width >= 10 && rect.height >= 10) {
        const dpr = Math.min(2.5, window.devicePixelRatio || 1);
        const pxW = Math.round(rect.width * dpr);
        const pxH = Math.round(rect.height * dpr);
        if (canvas.width !== pxW || canvas.height !== pxH) {
          canvas.width = pxW;
          canvas.height = pxH;
        }

        const { nodes, assocLinks: links, circuitLinks: circuits, constellation: cm, nodeMap: nm } =
          dataRef.current;
        seedPositions(false);

        const targetBlend = focusedIdRef.current != null ? 1 : 0;
        if (Math.abs(targetBlend - focusBlendRef.current) < 0.004) {
          focusBlendRef.current = targetBlend;
        } else {
          focusBlendRef.current += (targetBlend - focusBlendRef.current) * 0.14;
        }
        const focusBlend = focusBlendRef.current;

        const cam = camRef.current;
        if (cam.targetX != null && cam.targetY != null && cam.targetK != null) {
          const ease = 0.2;
          cam.x += (cam.targetX - cam.x) * ease;
          cam.y += (cam.targetY - cam.y) * ease;
          cam.k += (cam.targetK - cam.k) * ease;
          if (
            Math.abs(cam.targetX - cam.x) < 0.9 &&
            Math.abs(cam.targetY - cam.y) < 0.9 &&
            Math.abs(cam.targetK - cam.k) < 0.012
          ) {
            cam.x = cam.targetX;
            cam.y = cam.targetY;
            cam.k = cam.targetK;
            cam.targetX = null;
            cam.targetY = null;
            cam.targetK = null;
          }
        }

        const tSec = tsMs * 0.001;
        runForceTick(tSec, false);

        const isDark = darkRef.current;
        const hues = isDark ? HUES_DARK : HUES_LIGHT;
        const ink = isDark ? "#e7e5e4" : "#1c1917";
        const inkDim = isDark ? "#8a8680" : "#78716c";
        const halo = isDark ? "rgba(18, 20, 26, 0.88)" : "rgba(250, 249, 246, 0.92)";

        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        if (!nodes.length) {
          ctx.scale(dpr, dpr);
          ctx.fillStyle = inkDim;
          ctx.font = `13px ${CANVAS_FONT}`;
          ctx.textAlign = "center";
          ctx.fillText("暂无匹配的 Horon 记忆节点", rect.width / 2, rect.height / 2);
          rafId = requestAnimationFrame(draw);
          return;
        }

        ctx.scale(dpr, dpr);
        ctx.translate(rect.width / 2, rect.height / 2);
        ctx.scale(cam.k, cam.k);
        ctx.translate(-cam.x, -cam.y);

        const fl = focusLayoutRef.current;
        const fId = focusedIdRef.current;
        const isFocused = fId != null && fl != null;
        const focusCenterPos = isFocused ? posMapRef.current.get(fId) ?? { x: 0, y: 0 } : null;
        const hovId = hoveredIdRef.current;

        // 0. Subtle Focal Orbit rings & backdrop glow
        if (focusBlend > 0.02 && focusCenterPos) {
          ctx.save();
          const ringAlpha = 0.22 * focusBlend;
          const grad = ctx.createRadialGradient(
            focusCenterPos.x,
            focusCenterPos.y,
            14,
            focusCenterPos.x,
            focusCenterPos.y,
            210,
          );
          grad.addColorStop(0, `rgba(217, 119, 87, ${(0.095 * focusBlend).toFixed(3)})`);
          grad.addColorStop(1, "rgba(217, 119, 87, 0)");
          ctx.beginPath();
          ctx.arc(focusCenterPos.x, focusCenterPos.y, 210, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();

          ctx.setLineDash([4 / cam.k, 5 / cam.k]);
          ctx.strokeStyle = isDark
            ? `rgba(255,255,255,${ringAlpha.toFixed(3)})`
            : `rgba(28,25,23,${(ringAlpha * 0.72).toFixed(3)})`;
          ctx.lineWidth = 1 / cam.k;
          ctx.beginPath();
          ctx.arc(focusCenterPos.x, focusCenterPos.y, 182, 0, Math.PI * 2);
          ctx.stroke();

          if (fl && fl.kbSatellites.length) {
            ctx.strokeStyle = isDark
              ? `rgba(95,168,118,${(ringAlpha * 1.15).toFixed(3)})`
              : `rgba(63,125,88,${(ringAlpha * 0.95).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(focusCenterPos.x, focusCenterPos.y, 206, -0.95, 1.05);
            ctx.stroke();
          }
          ctx.setLineDash([]);
          ctx.restore();
        }

        // Hover neighbor set
        const hoverNeighbors = new Set<number>();
        if (hovId != null) {
          hoverNeighbors.add(hovId);
          for (const l of links) {
            if (l.source === hovId) hoverNeighbors.add(l.target);
            if (l.target === hovId) hoverNeighbors.add(l.source);
          }
          for (const ce of circuits) {
            if (ce.source === hovId) hoverNeighbors.add(ce.target);
            if (ce.target === hovId) hoverNeighbors.add(ce.source);
          }
          for (const sp of cm.spokes) {
            if (sp.source === hovId) hoverNeighbors.add(sp.target);
            if (sp.target === hovId) hoverNeighbors.add(sp.source);
          }
        }

        // 1. Tag constellation spokes
        if (showTagLinksRef.current || isFocused) {
          for (const sp of cm.spokes) {
            const p1 = posMapRef.current.get(sp.source);
            const p2 = posMapRef.current.get(sp.target);
            if (!p1 || !p2) continue;
            const idx = cm.tagHueIdx.get(sp.tag) ?? 0;
            const rgb = hues[idx % hues.length].dot;
            const inFocusPair =
              isFocused && fl != null && fl.orbitTargets.has(sp.source) && fl.orbitTargets.has(sp.target);
            if (!showTagLinksRef.current && !inFocusPair) continue;
            const hoverDim = hovId != null && !hoverNeighbors.has(sp.source) && !hoverNeighbors.has(sp.target);
            let alpha = hoverDim ? 0.07 : 0.24;
            if (focusBlend > 0.01) {
              alpha = inFocusPair ? Math.max(alpha, 0.34 * focusBlend) : alpha * (1 - 0.85 * focusBlend);
            }
            ctx.beginPath();
            ctx.setLineDash([4 / cam.k, 5 / cam.k]);
            ctx.moveTo(p1.x, p1.y);
            ctx.lineTo(p2.x, p2.y);
            ctx.strokeStyle = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
            ctx.lineWidth = (inFocusPair ? 1.3 : 1.0) / cam.k;
            ctx.stroke();
          }
          ctx.setLineDash([]);
        }

        // Connect tag fallback siblings in focus mode
        if (isFocused && fl && focusBlend > 0.05 && fl.leftKind === "tag" && focusCenterPos) {
          const tagCol = isDark ? "rgba(107, 156, 199," : "rgba(74, 120, 160,";
          for (const sid of fl.leftIds) {
            const ps = posMapRef.current.get(sid);
            if (!ps) continue;
            ctx.beginPath();
            ctx.setLineDash([4 / cam.k, 5 / cam.k]);
            ctx.moveTo(ps.x, ps.y);
            ctx.lineTo(focusCenterPos.x, focusCenterPos.y);
            ctx.strokeStyle = `${tagCol}${(0.44 * focusBlend).toFixed(3)})`;
            ctx.lineWidth = 1.3 / cam.k;
            ctx.stroke();
          }
          ctx.setLineDash([]);
        }

        // 2. Co-read associative curved wires + flowing light particles
        links.forEach((l, edgeIdx) => {
          const p1 = posMapRef.current.get(l.source);
          const p2 = posMapRef.current.get(l.target);
          if (!p1 || !p2) return;
          const attachedToFocus = isFocused && (l.source === fId || l.target === fId);
          const isHoverWire = hovId != null && (l.source === hovId || l.target === hovId);
          const hoverDim = hovId != null && !isHoverWire;
          const incomingToFocus = isFocused && l.target === fId;
          const wireRgb = isDark ? [107, 156, 199] : [74, 120, 160];
          const accRgb = [217, 119, 87];
          const col = isHoverWire || (attachedToFocus && !incomingToFocus) ? accRgb : wireRgb;
          let alpha = hoverDim ? 0.14 : 0.56;
          if (focusBlend > 0.01) {
            alpha = attachedToFocus ? Math.max(alpha, 0.86) : alpha * (1 - 0.88 * focusBlend);
          }
          const lw = ((attachedToFocus ? 1.65 : 1.2) + Math.min(1.8, (l.weight || 1) * 0.35)) / cam.k;

          const mx = (p1.x + p2.x) / 2;
          const my = (p1.y + p2.y) / 2;
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const cx = mx - dy * 0.11;
          const cy = my + dx * 0.11;

          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.quadraticCurveTo(cx, cy, p2.x, p2.y);
          ctx.strokeStyle = `rgba(${col[0]},${col[1]},${col[2]},${alpha.toFixed(3)})`;
          ctx.lineWidth = lw;
          ctx.stroke();

          if (alpha > 0.28) {
            const u = ((tSec * 0.36 + edgeIdx * 0.29) % 1 + 1) % 1;
            const om = 1 - u;
            const px = om * om * p1.x + 2 * om * u * cx + u * u * p2.x;
            const py = om * om * p1.y + 2 * om * u * cy + u * u * p2.y;
            ctx.beginPath();
            ctx.arc(px, py, (attachedToFocus ? 3.1 : 2.5) / cam.k, 0, Math.PI * 2);
            ctx.fillStyle =
              isHoverWire || (attachedToFocus && !incomingToFocus)
                ? "#ffd27a"
                : `rgba(${col[0]},${col[1]},${col[2]},0.92)`;
            ctx.fill();
          }

          if (attachedToFocus && focusBlend > 0.25) {
            const tn = nm.get(l.target);
            const tBaseR = l.target === fId ? 21 : (tn && isBootOrLit(tn) ? 15 : 13) + 3;
            const distTotal = Math.max(40, Math.hypot(dx, dy));
            const uEnd = Math.max(0.55, Math.min(0.92, 1 - (tBaseR + 5) / distTotal));
            const om = 1 - uEnd;
            const ax = om * om * p1.x + 2 * om * uEnd * cx + uEnd * uEnd * p2.x;
            const ay = om * om * p1.y + 2 * om * uEnd * cy + uEnd * uEnd * p2.y;
            const txVec = 2 * om * (cx - p1.x) + 2 * uEnd * (p2.x - cx);
            const tyVec = 2 * om * (cy - p1.y) + 2 * uEnd * (p2.y - cy);
            drawArrowHead(
              ctx,
              ax,
              ay,
              Math.atan2(tyVec, txVec),
              6 / cam.k,
              `rgba(${col[0]},${col[1]},${col[2]},${focusBlend.toFixed(2)})`,
            );
          }
        });

        // 2a. Horon Circuit Topology (compose arrows + inhibition coral —| caps)
        circuits.forEach((ce, cIdx) => {
          const p1 = posMapRef.current.get(ce.source);
          const p2 = posMapRef.current.get(ce.target);
          if (!p1 || !p2) return;
          const isInhibit = ce.kind === "inhibit";
          const attachedToFocus = isFocused && (ce.source === fId || ce.target === fId);
          const isHoverWire = hovId != null && (ce.source === hovId || ce.target === hovId);
          const hoverDim = hovId != null && !isHoverWire;
          let alpha = hoverDim ? 0.18 : isInhibit ? 0.8 : 0.78;
          if (focusBlend > 0.01) {
            alpha = attachedToFocus ? Math.max(alpha, 0.94) : alpha * (1 - 0.85 * focusBlend);
          }

          const rgb = isInhibit
            ? ce.status === "active"
              ? isDark
                ? [95, 168, 118]
                : [63, 125, 88]
              : isDark
                ? [224, 120, 106]
                : [200, 86, 72]
            : isDark
              ? [165, 154, 240]
              : [115, 102, 184];
          const colorStr = `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`;
          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const distTotal = Math.max(36, Math.hypot(dx, dy));
          const curveSign = isInhibit ? (cIdx % 2 === 0 ? -0.14 : 0.14) : 0.09;
          const mx = (p1.x + p2.x) / 2;
          const my = (p1.y + p2.y) / 2;
          const cx = mx - dy * curveSign;
          const cy = my + dx * curveSign;

          const tBaseR = ce.target === fId ? 22 : 16;
          const uEnd = Math.max(0.55, Math.min(0.92, 1 - (tBaseR + 6) / distTotal));
          const om = 1 - uEnd;
          const ax = om * om * p1.x + 2 * om * uEnd * cx + uEnd * uEnd * p2.x;
          const ay = om * om * p1.y + 2 * om * uEnd * cy + uEnd * uEnd * p2.y;
          const txVec = 2 * om * (cx - p1.x) + 2 * uEnd * (p2.x - cx);
          const tyVec = 2 * om * (cy - p1.y) + 2 * uEnd * (p2.y - cy);
          const ang = Math.atan2(tyVec, txVec);

          ctx.save();
          if (isInhibit) ctx.setLineDash([5 / cam.k, 4 / cam.k]);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.quadraticCurveTo(cx, cy, ax, ay);
          ctx.strokeStyle = colorStr;
          ctx.lineWidth = (attachedToFocus ? 2.0 : 1.55) / cam.k;
          ctx.stroke();
          ctx.setLineDash([]);

          if (isInhibit) {
            drawInhibitCap(ctx, ax, ay, ang, 6.2 / cam.k, colorStr);
          } else {
            drawArrowHead(ctx, ax, ay, ang, 5.8 / cam.k, colorStr);
            if (alpha > 0.3) {
              const u = ((tSec * 0.42 + cIdx * 0.31) % 1 + 1) % 1;
              const omp = 1 - u;
              const px = omp * omp * p1.x + 2 * omp * u * cx + u * u * ax;
              const py = omp * omp * p1.y + 2 * omp * u * cy + u * u * ay;
              ctx.beginPath();
              ctx.arc(px, py, 2.6 / cam.k, 0, Math.PI * 2);
              ctx.fillStyle = colorStr;
              ctx.fill();
            }
          }
          ctx.restore();
        });

        // 2b. Obsidian kb: hexagon satellites in Focus Mode
        if (isFocused && fl && focusBlend > 0.05 && focusCenterPos && fl.kbSatellites.length) {
          const sageRgb = isDark ? [95, 168, 118] : [63, 125, 88];
          fl.kbSatellites.forEach((sat, sIdx) => {
            const satAlpha = Math.min(1, sat.alpha) * focusBlend;
            if (satAlpha <= 0.02) return;
            const mx = (focusCenterPos.x + sat.x) / 2;
            const my = (focusCenterPos.y + sat.y) / 2;
            const dx = sat.x - focusCenterPos.x;
            const dy = sat.y - focusCenterPos.y;
            const cx = mx - dy * 0.1;
            const cy = my + dx * 0.1;

            ctx.save();
            ctx.globalAlpha = satAlpha;
            ctx.beginPath();
            ctx.setLineDash([5 / cam.k, 4 / cam.k]);
            ctx.moveTo(focusCenterPos.x, focusCenterPos.y);
            ctx.quadraticCurveTo(cx, cy, sat.x, sat.y);
            ctx.strokeStyle = `rgba(${sageRgb[0]},${sageRgb[1]},${sageRgb[2]},0.78)`;
            ctx.lineWidth = 1.55 / cam.k;
            ctx.stroke();
            ctx.setLineDash([]);

            const u = ((tSec * 0.34 + sIdx * 0.23) % 1 + 1) % 1;
            const om = 1 - u;
            const px = om * om * focusCenterPos.x + 2 * om * u * cx + u * u * sat.x;
            const py = om * om * focusCenterPos.y + 2 * om * u * cy + u * u * sat.y;
            ctx.beginPath();
            ctx.arc(px, py, 2.7 / cam.k, 0, Math.PI * 2);
            ctx.fillStyle = `rgb(${sageRgb[0]},${sageRgb[1]},${sageRgb[2]})`;
            ctx.fill();

            const isHovSat = hoveredSatRef.current === sat.ref;
            const sr = isHovSat ? 15 : 13;
            if (isHovSat) {
              ctx.beginPath();
              ctx.arc(sat.x, sat.y, sr + 4.5 / cam.k, 0, Math.PI * 2);
              ctx.strokeStyle = `rgb(${sageRgb[0]},${sageRgb[1]},${sageRgb[2]})`;
              ctx.lineWidth = 1.6 / cam.k;
              ctx.stroke();
            }

            // Crisp hexagon orb for Obsidian kb: satellite
            ctx.beginPath();
            for (let k = 0; k < 6; k++) {
              const ang = (Math.PI / 3) * k - Math.PI / 6;
              const vx = sat.x + Math.cos(ang) * sr;
              const vy = sat.y + Math.sin(ang) * sr;
              if (k === 0) ctx.moveTo(vx, vy);
              else ctx.lineTo(vx, vy);
            }
            ctx.closePath();
            ctx.fillStyle = `rgb(${sageRgb[0]},${sageRgb[1]},${sageRgb[2]})`;
            ctx.fill();
            ctx.lineWidth = 1.4 / cam.k;
            ctx.strokeStyle = isDark ? "rgba(255,255,255,0.28)" : "rgba(28,25,23,0.18)";
            ctx.stroke();

            ctx.font = `600 ${(9.5 / Math.sqrt(cam.k)).toFixed(1)}px ${MONO_FONT}`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillStyle = "#fff";
            ctx.fillText("kb", sat.x, sat.y);

            const lbl = sat.title.length > 20 ? `${sat.title.slice(0, 19)}…` : sat.title;
            const fSize = Math.max(9.5, 11 / Math.sqrt(cam.k));
            ctx.font = `500 ${fSize.toFixed(1)}px ${CANVAS_FONT}`;
            ctx.textBaseline = "top";
            ctx.lineWidth = 3.2 / cam.k;
            ctx.strokeStyle = halo;
            ctx.strokeText(lbl, sat.x, sat.y + sr + 5 / cam.k);
            ctx.fillStyle = isDark ? "#9fd6b1" : "#2b5e40";
            ctx.fillText(lbl, sat.x, sat.y + sr + 5 / cam.k);
            ctx.restore();
          });
        }

        // 3. Living Constellation Nodes (role geometry + breathing halo + collision-avoided labels)
        type LabelBox = { x0: number; y0: number; x1: number; y1: number };
        const placedBoxes: LabelBox[] = [];
        const boxesOverlap = (a: LabelBox, b: LabelBox) =>
          !(a.x1 < b.x0 || a.x0 > b.x1 || a.y1 < b.y0 || a.y0 > b.y1);
        const tryPlaceBox = (box: LabelBox, force: boolean): boolean => {
          if (!force && placedBoxes.some((b) => boxesOverlap(box, b))) return false;
          placedBoxes.push(box);
          return true;
        };

        // Draw orbs first, then sort labels by visual priority (focused/hovered > lit > high degree)
        const pendingLabels: {
          priority: number;
          force: boolean;
          posX: number;
          posY: number;
          r: number;
          alpha: number;
          lit: boolean;
          isCenterFocal: boolean;
          inOrbit: boolean;
          hovered: boolean;
          title: string;
          summary?: string;
        }[] = [];

        for (const n of nodes) {
          const pos = posMapRef.current.get(n.id);
          if (!pos) continue;
          const lit = isBootOrLit(n);
          const hovered = hovId === n.id;
          const selected = selectedIdRef.current === n.id;
          const isCenterFocal = isFocused && fId === n.id;
          const inOrbit = isFocused && fl != null && fl.orbitTargets.has(n.id);
          const recallDim = hasRecallRef.current && !isFocused && !lit && hovId == null;
          const hoverDim = hovId != null && !hoverNeighbors.has(n.id);

          let nodeAlpha = 1;
          if (focusBlend > 0.01 && !inOrbit) {
            nodeAlpha = Math.max(0.13, 1 - 0.87 * focusBlend);
          } else if (hoverDim) {
            nodeAlpha = 0.24;
          } else if (recallDim) {
            nodeAlpha = 0.32;
          }

          const pTag = cm.primaryTagOf.get(n.id);
          const hue = hues[roleColorIndex(n, pTag, cm.tagHueIdx) % hues.length];
          const dotCol = hue.dot;

          const baseR = lit ? 14.5 : 12.5 + Math.min(3.5, n.degree * 0.5);
          const r = isCenterFocal ? baseR + 7.5 * focusBlend : hovered ? baseR + 2 : baseR;

          ctx.save();
          ctx.globalAlpha = nodeAlpha;

          // Breathing halo for boot / recalled / active / center-focal nodes
          if (lit || isCenterFocal) {
            const pulse = 0.5 + 0.5 * Math.sin(tSec * 2.2 + pos.phase);
            const haloR = r + 10 + pulse * 6;
            const grad = ctx.createRadialGradient(pos.x, pos.y, r * 0.4, pos.x, pos.y, haloR);
            const hRgb = n.role === "trigger" ? dotCol : [217, 119, 87];
            grad.addColorStop(0, `rgba(${hRgb[0]},${hRgb[1]},${hRgb[2]},${isDark ? 0.46 : 0.36})`);
            grad.addColorStop(1, `rgba(${hRgb[0]},${hRgb[1]},${hRgb[2]},0)`);
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, haloR, 0, Math.PI * 2);
            ctx.fillStyle = grad;
            ctx.fill();
          }

          if (isCenterFocal || selected || hovered) {
            ctx.beginPath();
            ctx.arc(pos.x, pos.y, r + (isCenterFocal ? 5.5 : 4.2) / cam.k, 0, Math.PI * 2);
            ctx.strokeStyle = "#d97757";
            ctx.lineWidth = (isCenterFocal ? 2.1 : 1.5) / cam.k;
            ctx.stroke();
          }

          // Role geometry: ○ sensor | ■ guard | ◆ trigger/logic | ● plain
          ctx.beginPath();
          if (n.role === "trigger" || n.role === "logic") {
            const dr = r * 1.12;
            ctx.moveTo(pos.x, pos.y - dr);
            ctx.lineTo(pos.x + dr, pos.y);
            ctx.lineTo(pos.x, pos.y + dr);
            ctx.lineTo(pos.x - dr, pos.y);
            ctx.closePath();
          } else if (n.role === "guard") {
            const hr = r * 0.88;
            ctx.roundRect(pos.x - hr, pos.y - hr, hr * 2, hr * 2, 4);
          } else {
            ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
          }

          if (n.role === "sensor") {
            ctx.fillStyle = isDark ? "#131720" : "#faf9f6";
            ctx.fill();
            ctx.lineWidth = 2.4 / cam.k;
            ctx.strokeStyle = `rgb(${dotCol[0]},${dotCol[1]},${dotCol[2]})`;
            ctx.stroke();
          } else {
            ctx.fillStyle =
              isCenterFocal || (n.recallScore != null && n.recallScore >= 0.45)
                ? "#d97757"
                : `rgb(${dotCol[0]},${dotCol[1]},${dotCol[2]})`;
            ctx.fill();
            ctx.lineWidth = 1.35 / cam.k;
            ctx.strokeStyle = isDark ? "rgba(255,255,255,0.22)" : "rgba(28,25,23,0.18)";
            ctx.stroke();
          }

          // Tiny sage KB indicator dot on top-right of orb when linked to Obsidian Vault
          if (n.kb_path && !isFocused) {
            ctx.beginPath();
            ctx.arc(pos.x + r * 0.78, pos.y - r * 0.78, 3.2 / Math.sqrt(cam.k), 0, Math.PI * 2);
            ctx.fillStyle = isDark ? "#5fa876" : "#3f7d58";
            ctx.fill();
          }

          // #id inside orb
          const idSize = (isCenterFocal ? 11 : 9.6) / Math.sqrt(cam.k);
          ctx.font = `600 ${idSize.toFixed(1)}px ${MONO_FONT}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillStyle = n.role === "sensor" ? ink : "#fff";
          ctx.fillText(`#${n.id}`, pos.x, pos.y);

          // Queue label for collision-aware second pass (keeps orb rendering clean and prevents text overlap)
          const showLabel = !isFocused || inOrbit || hovered || focusBlend < 0.45;
          if (showLabel) {
            const titleBase = n.display_title || n.name;
            const rawLbl = n.recallScore != null ? `${titleBase} (${n.recallScore.toFixed(2)})` : titleBase;
            const prio =
              (isCenterFocal ? 1000 : 0) +
              (hovered ? 900 : 0) +
              (selected ? 700 : 0) +
              (inOrbit ? 400 : 0) +
              (lit ? 200 : 0) +
              n.degree * 5;
            pendingLabels.push({
              priority: prio,
              force: isCenterFocal || hovered || selected,
              posX: pos.x,
              posY: pos.y,
              r,
              alpha: nodeAlpha,
              lit,
              isCenterFocal,
              inOrbit,
              hovered,
              title: rawLbl,
              summary: n.summary,
            });
          }

          ctx.restore();
        }

        // 4. Priority-sorted collision-avoiding label pass (using ctx.measureText)
        pendingLabels.sort((a, b) => b.priority - a.priority);
        const padX = 4 / cam.k;
        const padY = 2.5 / cam.k;
        for (const item of pendingLabels) {
          const fontSize = Math.max(10, (item.isCenterFocal ? 12.8 : 11.4) / Math.sqrt(cam.k));
          ctx.save();
          ctx.globalAlpha = item.alpha;
          ctx.font = `${item.lit || item.isCenterFocal ? "650" : "550"} ${fontSize.toFixed(1)}px ${CANVAS_FONT}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          const maxTitlePx = 152 / Math.sqrt(cam.k);
          let lbl = item.title;
          while (lbl.length > 6 && ctx.measureText(lbl).width > maxTitlePx) {
            lbl = `${lbl.slice(0, -2)}…`;
          }
          const lblW = ctx.measureText(lbl).width;
          const lblY = item.posY + item.r + 5 / cam.k;
          const lblH = fontSize / cam.k;
          const titleBox: LabelBox = {
            x0: item.posX - lblW / 2 - padX,
            y0: lblY - padY,
            x1: item.posX + lblW / 2 + padX,
            y1: lblY + lblH + padY,
          };
          if (tryPlaceBox(titleBox, item.force)) {
            ctx.lineWidth = 3.4 / cam.k;
            ctx.strokeStyle = halo;
            ctx.strokeText(lbl, item.posX, lblY);
            ctx.fillStyle = item.isCenterFocal ? (isDark ? "#f4b29c" : "#8e3f34") : ink;
            ctx.fillText(lbl, item.posX, lblY);

            // Second line summary: only draw if it fits without colliding with any already-placed label
            if (
              item.summary &&
              (item.isCenterFocal || item.inOrbit || item.hovered || (item.lit && !isFocused && cam.k >= 0.78))
            ) {
              const subSize = Math.max(8.8, 9.6 / Math.sqrt(cam.k));
              ctx.font = `400 ${subSize.toFixed(1)}px ${CANVAS_FONT}`;
              const maxSubPx = 148 / Math.sqrt(cam.k);
              let subText = item.summary;
              while (subText.length > 6 && ctx.measureText(subText).width > maxSubPx) {
                subText = `${subText.slice(0, -2)}…`;
              }
              const subW = ctx.measureText(subText).width;
              const subY = item.posY + item.r + (5 + fontSize + 3.5) / cam.k;
              const subH = subSize / cam.k;
              const subBox: LabelBox = {
                x0: item.posX - subW / 2 - padX,
                y0: subY - padY,
                x1: item.posX + subW / 2 + padX,
                y1: subY + subH + padY,
              };
              if (tryPlaceBox(subBox, item.hovered || item.isCenterFocal)) {
                ctx.lineWidth = 2.8 / cam.k;
                ctx.strokeStyle = halo;
                ctx.strokeText(subText, item.posX, subY);
                ctx.fillStyle = inkDim;
                ctx.fillText(subText, item.posX, subY);
              }
            }
          }
          ctx.restore();
        }
      }

      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, [runForceTick, seedPositions]);

  // Pointer & wheel interaction handlers (drag nodes, pan/zoom canvas, click to orbit, click KB orb to open Wiki)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const screenToWorld = (clientX: number, clientY: number) => {
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      const cam = camRef.current;
      return {
        sx,
        sy,
        rect,
        wx: (sx - rect.width / 2) / cam.k + cam.x,
        wy: (sy - rect.height / 2) / cam.k + cam.y,
      };
    };

    const hitTestKbSat = (wx: number, wy: number): KbSatellite | null => {
      const fl = focusLayoutRef.current;
      if (focusedIdRef.current == null || !fl || focusBlendRef.current < 0.25) return null;
      const hitR = 18 / Math.sqrt(camRef.current.k);
      for (const sat of fl.kbSatellites) {
        if (Math.hypot(wx - sat.x, wy - sat.y) <= hitR) return sat;
      }
      return null;
    };

    const hitTestNode = (wx: number, wy: number): HoronGraphNode | null => {
      const { nodes } = dataRef.current;
      const hitPad = 8 / camRef.current.k;
      for (let i = nodes.length - 1; i >= 0; i--) {
        const n = nodes[i];
        const p = posMapRef.current.get(n.id);
        if (!p) continue;
        const r = (focusedIdRef.current === n.id ? 22 : 16) + hitPad;
        if (Math.hypot(wx - p.x, wy - p.y) <= r) return n;
      }
      return null;
    };

    let mode: "node" | "kb" | "pan" | null = null;
    let dragCid: number | null = null;
    let clickSat: KbSatellite | null = null;
    let startX = 0;
    let startY = 0;
    let panOriginX = 0;
    let panOriginY = 0;
    let moved = 0;

    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0) return;
      const { wx, wy } = screenToWorld(ev.clientX, ev.clientY);
      startX = ev.clientX;
      startY = ev.clientY;
      moved = 0;
      setTooltip(null);

      const satHit = hitTestKbSat(wx, wy);
      if (satHit) {
        mode = "kb";
        clickSat = satHit;
      } else {
        const hit = hitTestNode(wx, wy);
        if (hit) {
          mode = "node";
          dragCid = hit.id;
          const p = posMapRef.current.get(hit.id);
          if (p) p.pinned = true;
        } else {
          mode = "pan";
          panOriginX = camRef.current.x;
          panOriginY = camRef.current.y;
          camRef.current.targetX = null;
        }
      }
      canvas.classList.add("dragging");
      try {
        canvas.setPointerCapture(ev.pointerId);
      } catch {
        // ignore
      }
    };

    const onPointerMove = (ev: PointerEvent) => {
      const { sx, sy, rect, wx, wy } = screenToWorld(ev.clientX, ev.clientY);
      if (mode === "node" && dragCid != null) {
        moved = Math.hypot(ev.clientX - startX, ev.clientY - startY);
        const p = posMapRef.current.get(dragCid);
        if (p) {
          p.x = wx;
          p.y = wy;
          p.vx = 0;
          p.vy = 0;
        }
        return;
      }
      if (mode === "kb") {
        moved = Math.hypot(ev.clientX - startX, ev.clientY - startY);
        return;
      }
      if (mode === "pan") {
        moved = Math.hypot(ev.clientX - startX, ev.clientY - startY);
        camRef.current.x = panOriginX - (ev.clientX - startX) / camRef.current.k;
        camRef.current.y = panOriginY - (ev.clientY - startY) / camRef.current.k;
        return;
      }

      const satHit = hitTestKbSat(wx, wy);
      const hit = satHit ? null : hitTestNode(wx, wy);
      hoveredSatRef.current = satHit ? satHit.ref : null;
      hoveredIdRef.current = hit ? hit.id : null;
      canvas.style.cursor = satHit || hit ? "pointer" : "grab";

      if (satHit) {
        setTooltip({
          x: Math.min(rect.width - 270, Math.max(12, sx + 14)),
          y: Math.min(rect.height - 92, Math.max(12, sy + 14)),
          title: satHit.title,
          meta: `Obsidian Vault · ${satHit.ref}`,
          body: "点击在科研知识库 (SAG2-Wiki) 中打开完整笔记 ↗",
          isKb: true,
        });
      } else if (hit) {
        setTooltip({
          x: Math.min(rect.width - 290, Math.max(12, sx + 14)),
          y: Math.min(rect.height - 108, Math.max(12, sy + 14)),
          title: `${hit.display_title}`,
          meta: `#${hit.id} · ${hit.name} · ${resolveNodeRoleLabel(hit.role, hit.kind)}${hit.target_id ? ` · ${hit.target_id}` : ""}${hit.recallScore != null ? ` · 召回 ${hit.recallScore.toFixed(2)}` : ""}`,
          body: hit.when_to_read || "点击原位聚焦并展开详情抽屉",
        });
      } else {
        setTooltip(null);
      }
    };

    const finishPointer = () => {
      canvas.classList.remove("dragging");
      if (mode === "kb" && clickSat) {
        const ref = clickSat.ref;
        mode = null;
        clickSat = null;
        if (moved < 5) onOpenWiki?.(ref);
        return;
      }
      if (mode === "node" && dragCid != null) {
        const cid = dragCid;
        const p = posMapRef.current.get(cid);
        if (p) p.pinned = false;
        mode = null;
        dragCid = null;
        if (moved < 5) {
          if (focusedIdRef.current === cid) {
            onNodeFocus?.(cid);
          } else {
            enterFocus(cid, true);
          }
        }
        return;
      }
      if (mode === "pan" && moved < 5 && focusedIdRef.current != null) {
        mode = null;
        exitFocus();
        return;
      }
      mode = null;
      dragCid = null;
      clickSat = null;
    };

    const onPointerLeave = () => {
      if (!mode) {
        hoveredIdRef.current = null;
        hoveredSatRef.current = null;
        setTooltip(null);
      }
    };

    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      camRef.current.targetX = null;
      const factor = ev.deltaY < 0 ? 1.1 : 0.9;
      const nextK = Math.max(0.45, Math.min(2.8, camRef.current.k * factor));
      const { wx, wy, sx, sy, rect } = screenToWorld(ev.clientX, ev.clientY);
      camRef.current.k = nextK;
      camRef.current.x = wx - (sx - rect.width / 2) / nextK;
      camRef.current.y = wy - (sy - rect.height / 2) / nextK;
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", finishPointer);
    canvas.addEventListener("pointercancel", finishPointer);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", finishPointer);
      canvas.removeEventListener("pointercancel", finishPointer);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("wheel", onWheel);
    };
  }, [enterFocus, exitFocus, onNodeFocus, onOpenWiki]);

  const controlsRight = inspectorOpen ? inspectorWidth + 18 : 12;

  return (
    <div ref={stageRef} className="horon-constellation-stage">
      <canvas ref={canvasRef} className="horon-constellation-canvas" />

      {/* Top-Left HUD: Constellation Legend (Overview) OR Breadcrumb Trail (Focal Orbit) */}
      {focusedId == null ? (
        <div className="galaxy-hud-tl">
          <span className="hud-item">
            <span className="hud-dot is-terra" />
            呼吸光晕 (点亮/核心)
          </span>
          <span className="hud-item mono">○ sensor · ■ guard · ◆ trigger · ● 知识</span>
          <span className="hud-item mono">⋯ 共读 · → 触发 · —| 抑制</span>
          <span className="hud-item">拖拽 / 滚轮缩放 / 点击节点原位聚焦</span>
        </div>
      ) : (
        <div className="galaxy-hud-tl is-interactive">
          <button type="button" className="hud-btn is-outline" onClick={exitFocus}>
            ← 返回星图
          </button>
          <div className="focus-crumb">
            {trail.map((cid, idx) => {
              const n = nodeMap.get(cid);
              const isLast = idx === trail.length - 1;
              return (
                <React.Fragment key={`${cid}-${idx}`}>
                  {idx > 0 && <span className="hud-sep">→</span>}
                  <button
                    type="button"
                    className={isLast ? "is-current" : ""}
                    onClick={() => {
                      setTrail((prev) => prev.slice(0, idx + 1));
                      enterFocus(cid, false);
                    }}
                  >
                    #{cid} {n?.display_title ?? n?.name ?? ""}
                  </button>
                </React.Fragment>
              );
            })}
          </div>
          <span className="mono hud-hint">← 入向/同星座 · 中心焦点 · 出向/Obsidian kb →</span>
        </div>
      )}

      {/* Top-Right HUD: Inspector Drawer Toggle */}
      {selectedId != null && onToggleInspector && (
        <div className="galaxy-hud-tr" style={{ right: controlsRight }}>
          <button type="button" className="hud-btn" onClick={onToggleInspector}>
            {inspectorOpen ? "收起抽屉" : "详情抽屉"}
          </button>
        </div>
      )}

      {/* Floating Hover Tooltip */}
      {tooltip && (
        <div
          className={`galaxy-tip ${tooltip.isKb ? "is-kb" : ""}`}
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          <div className="galaxy-tip-title">{tooltip.title}</div>
          <div className="galaxy-tip-meta mono">{tooltip.meta}</div>
          <div className="galaxy-tip-body">{tooltip.body}</div>
        </div>
      )}

      {/* Bottom-Right HUD: Constellation Links Toggle + Fit + Reset Layout */}
      <div className="galaxy-hud-br" style={{ right: controlsRight }}>
        <label className="hud-check">
          <input
            type="checkbox"
            checked={showTagLinks}
            onChange={(e) => setShowTagLinks(e.target.checked)}
          />
          <span>星座连线</span>
        </label>
        <button type="button" className="hud-btn" onClick={() => fitCamera(false)}>
          适应画布
        </button>
        <button
          type="button"
          className="hud-btn"
          onClick={() => {
            seedPositions(true);
            fitCamera(false);
          }}
        >
          重置布局
        </button>
      </div>
    </div>
  );
}

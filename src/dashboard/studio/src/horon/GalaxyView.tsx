import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from "d3-force";
import {
  Activity,
  BookOpen,
  ChevronLeft,
  Maximize2,
  Minus,
  Plus,
  Radio,
  Shield,
  Sparkles,
} from "lucide-react";
import type { HoronGraphData, HoronGraphLink, HoronGraphNode } from "./adapter";
import {
  COMPACT_NODE_THRESHOLD,
  COMPACT_ZOOM_THRESHOLD,
  EDGE_CULL_THRESHOLD,
  resolveRectCollisionsQuadtree,
  VIEWPORT_CULL_THRESHOLD,
} from "./graphScale";
import {
  buildRectBezier,
  NodeRoleIcon,
  resolveNodeRoleLabel,
  resolveNodeTone,
} from "./nodeMeta";

interface Props {
  data: HoronGraphData;
  selectedId: number | null;
  hasRecall: boolean;
  inspectorOpen: boolean;
  inspectorWidth: number;
  activeClusterLabel?: string | null;
  onExitCluster?: () => void;
  onClearSelection?: () => void;
  onNodeClick: (id: number) => void;
  onNodeDoubleClick?: (id: number) => void;
}

interface SimNode extends SimulationNodeDatum {
  id: number;
  node: HoronGraphNode;
}

interface SimLink extends SimulationLinkDatum<SimNode> {
  kind: HoronGraphLink["kind"];
  status: string | null;
  sourceId: number;
  targetId: number;
}

const FULL_CARD_W = 244;
const FULL_CARD_H = 88;
const COMPACT_CARD_W = 204;
const COMPACT_CARD_H = 40;
const GRID_SIZE = 24;

export default function GalaxyView({
  data,
  selectedId,
  hasRecall,
  inspectorOpen,
  inspectorWidth,
  activeClusterLabel,
  onExitCluster,
  onClearSelection,
  onNodeClick,
  onNodeDoubleClick,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const nodeElsRef = useRef<Map<number, HTMLDivElement>>(new Map());
  const simRef = useRef<ReturnType<typeof forceSimulation<SimNode>> | null>(null);
  const simNodesRef = useRef<SimNode[]>([]);
  const simLinksRef = useRef<SimLink[]>([]);
  const posCacheRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const lastClickRef = useRef<{ id: number; at: number } | null>(null);

  const [dimensions, setDimensions] = useState({ width: 1020, height: 580 });
  const dimsRef = useRef(dimensions);
  const [hoveredId, setHoveredId] = useState<number | null>(null);
  const [simNodes, setSimNodes] = useState<SimNode[]>([]);
  const [simLinks, setSimLinks] = useState<SimLink[]>([]);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const userInteractedRef = useRef(false);
  const isPanning = useRef(false);
  const panStart = useRef({ x: 0, y: 0 });
  const panOrigin = useRef({ x: 0, y: 0 });

  const rightInset = inspectorOpen ? Math.min(inspectorWidth + 16, dimensions.width * 0.48) : 0;

  // Adaptive Semantic LOD: automatically use sleek compact pill cards for 25+ nodes or zoomed-out views
  const isCompactDensity = data.nodes.length > COMPACT_NODE_THRESHOLD;
  const isCompactLod = isCompactDensity || zoom < COMPACT_ZOOM_THRESHOLD;
  const nominalW = isCompactDensity ? COMPACT_CARD_W : FULL_CARD_W;
  const nominalH = isCompactDensity ? COMPACT_CARD_H : FULL_CARD_H;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const sync = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const next = { width: Math.round(rect.width), height: Math.round(rect.height) };
        dimsRef.current = next;
        setDimensions(next);
      }
    };
    sync();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const { width, height } = entries[0].contentRect;
      if (width > 0 && height > 0) {
        const next = { width: Math.round(width), height: Math.round(height) };
        dimsRef.current = next;
        setDimensions(next);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Non-passive wheel listener for smooth zoom without browser warnings
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      userInteractedRef.current = true;
      setZoom((z) => Math.max(0.32, Math.min(2.0, z - e.deltaY * 0.001)));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const nodeMap = useMemo(() => new Map(data.nodes.map((n) => [n.id, n])), [data.nodes]);

  const topologyKey = useMemo(
    () =>
      data.nodes.map((n) => n.id).join(",") +
      "|" +
      data.links
        .map((l) => {
          const s = typeof l.source === "object" ? l.source.id : l.source;
          const t = typeof l.target === "object" ? l.target.id : l.target;
          return `${s}-${t}-${l.kind}`;
        })
        .join(","),
    [data.nodes, data.links],
  );

  // Zero-rerender direct DOM + SVG path synchronization during drag ticks
  const syncDomPositions = useCallback(() => {
    const nodes = simNodesRef.current;
    const links = simLinksRef.current;
    const byId = new Map<number, SimNode>();

    for (const sn of nodes) {
      byId.set(sn.id, sn);
      if (sn.x !== undefined && sn.y !== undefined) {
        posCacheRef.current.set(sn.id, { x: sn.x, y: sn.y });
      }
      const el = nodeElsRef.current.get(sn.id);
      if (!el) continue;
      const w = el.offsetWidth || nominalW;
      const h = el.offsetHeight || nominalH;
      el.style.transform = `translate(${Math.round((sn.x ?? 0) - w / 2)}px, ${Math.round((sn.y ?? 0) - h / 2)}px)`;
    }

    const svg = svgRef.current;
    if (!svg) return;
    links.forEach((l, idx) => {
      const pathEls = svg.querySelectorAll<SVGPathElement>(`[data-edge-idx="${idx}"]`);
      if (pathEls.length === 0) return;
      const snA = byId.get(l.sourceId);
      const snB = byId.get(l.targetId);
      if (!snA || !snB) return;
      const elA = nodeElsRef.current.get(snA.id);
      const elB = nodeElsRef.current.get(snB.id);
      const geom = buildRectBezier(
        snA.x ?? 0,
        snA.y ?? 0,
        elA?.offsetWidth || nominalW,
        elA?.offsetHeight || nominalH,
        snB.x ?? 0,
        snB.y ?? 0,
        elB?.offsetWidth || nominalW,
        elB?.offsetHeight || nominalH,
        4,
      );
      pathEls.forEach((p) => p.setAttribute("d", geom.d));
      const pillEl = svg.querySelector<SVGGElement>(`[data-pill-idx="${idx}"]`);
      if (pillEl) {
        pillEl.setAttribute("transform", `translate(${geom.mx.toFixed(1)}, ${geom.my.toFixed(1)})`);
      }
    });
  }, [nominalW, nominalH]);

  const computeFit = useCallback(
    (nodes: SimNode[], inset: number) => {
      const { width, height } = dimsRef.current;
      if (nodes.length === 0 || width <= 0 || height <= 0) return;
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const n of nodes) {
        const el = nodeElsRef.current.get(n.id);
        const w = el?.offsetWidth || nominalW;
        const h = el?.offsetHeight || nominalH;
        const x = n.x ?? width / 2;
        const y = n.y ?? height / 2;
        minX = Math.min(minX, x - w / 2);
        maxX = Math.max(maxX, x + w / 2);
        minY = Math.min(minY, y - h / 2);
        maxY = Math.max(maxY, y + h / 2);
      }
      const visW = Math.max(280, width - inset);
      const padX = 48;
      const padY = 76;
      const spanX = Math.max(120, maxX - minX);
      const spanY = Math.max(100, maxY - minY);
      const minZoom = 0.28;
      const fitZ = Math.max(
        minZoom,
        Math.min(1.04, Math.min((visW - padX * 2) / spanX, (height - padY * 2) / spanY)),
      );
      const midX = (minX + maxX) / 2;
      const midY = (minY + maxY) / 2;
      const targetCenterX = visW / 2;
      const targetCenterY = (height - 28) / 2;
      setZoom(fitZ);
      setPan({
        x: targetCenterX - width / 2 + (width / 2 - midX) * fitZ,
        y: targetCenterY - height / 2 + (height / 2 - midY) * fitZ,
      });
    },
    [nominalW, nominalH],
  );

  // Build & pre-settle d3-force simulation using O(N log N) quadtree rectangle collision
  useEffect(() => {
    const cx = dimsRef.current.width / 2;
    const cy = dimsRef.current.height / 2;
    const nTotal = data.nodes.length;
    const isLarge = nTotal > COMPACT_NODE_THRESHOLD;

    const inhibPairs: [number, number][] = [];
    for (const l of data.links) {
      if (l.kind === "inhibition") {
        const s = typeof l.source === "object" ? l.source.id : l.source;
        const t = typeof l.target === "object" ? l.target.id : l.target;
        inhibPairs.push([s, t]);
      }
    }

    const byId = new Map(data.nodes.map((n) => [n.id, n]));
    const placedIds = new Set<number>();
    const seededCoords = new Map<number, { x: number; y: number }>();

    if (!isLarge) {
      // Landscape uncrossed wing geometry for <= 24 cards
      const pairCols = Math.max(1, inhibPairs.length);
      inhibPairs.forEach(([sId, gId], idx) => {
        const wingX =
          pairCols === 1 ? cx : cx + (idx / (pairCols - 1) - 0.5) * 620;
        const topY = cy - 165;
        if (byId.has(sId) && !placedIds.has(sId)) {
          seededCoords.set(sId, { x: wingX - 150, y: topY });
          placedIds.add(sId);
        }
        if (byId.has(gId) && !placedIds.has(gId)) {
          seededCoords.set(gId, { x: wingX + 150, y: topY + (idx % 2 === 0 ? 18 : -18) });
          placedIds.add(gId);
        }
      });

      const rest = data.nodes.filter((n) => !placedIds.has(n.id)).sort((a, b) => a.id - b.id);
      const cols = Math.min(3, Math.max(1, Math.ceil(rest.length / 2)));
      rest.forEach((n, idx) => {
        const row = Math.floor(idx / cols);
        const col = idx % cols;
        const itemsInRow = Math.min(cols, rest.length - row * cols);
        seededCoords.set(n.id, {
          x: cx + (col - (itemsInRow - 1) / 2) * 320,
          y: cy + 45 + row * 145,
        });
        placedIds.add(n.id);
      });
    } else {
      // Structured multi-column semantic grid seed for 25..300+ compact pill cards (fast convergence, zero tangling)
      const ordered = [...data.nodes].sort(
        (a, b) =>
          String(a.target_id ?? "ZZZ").localeCompare(String(b.target_id ?? "ZZZ")) ||
          a.role.localeCompare(b.role) ||
          a.id - b.id,
      );
      const cols = Math.max(4, Math.ceil(Math.sqrt(nTotal * 1.8)));
      const rows = Math.ceil(nTotal / cols);
      const stepX = COMPACT_CARD_W + 34;
      const stepY = COMPACT_CARD_H + 28;
      ordered.forEach((n, idx) => {
        const row = Math.floor(idx / cols);
        const col = idx % cols;
        seededCoords.set(n.id, {
          x: cx + (col - (cols - 1) / 2) * stepX,
          y: cy + (row - (rows - 1) / 2) * stepY,
        });
      });
    }

    const nodes: SimNode[] = data.nodes.map((n) => {
      const cached = !isLarge ? posCacheRef.current.get(n.id) : undefined;
      if (cached) return { id: n.id, node: n, x: cached.x, y: cached.y };
      const seed = seededCoords.get(n.id) ?? { x: cx, y: cy };
      return { id: n.id, node: n, x: seed.x, y: seed.y };
    });

    const links: SimLink[] = data.links.map((l) => {
      const sourceId = typeof l.source === "object" ? l.source.id : l.source;
      const targetId = typeof l.target === "object" ? l.target.id : l.target;
      return {
        source: sourceId,
        target: targetId,
        sourceId,
        targetId,
        kind: l.kind,
        status: l.status,
      };
    });

    const getDim = (sn: SimNode) => {
      const el = nodeElsRef.current.get(sn.id);
      if (el && el.offsetWidth > 0) return { w: el.offsetWidth, h: el.offsetHeight };
      return { w: nominalW, h: nominalH };
    };

    const padX = isLarge ? 18 : 34;
    const padY = isLarge ? 14 : 26;

    if (simRef.current) simRef.current.stop();

    const sim = forceSimulation<SimNode>(nodes)
      .force(
        "link",
        forceLink<SimNode, SimLink>(links)
          .id((d) => d.id)
          .distance((l) => (l.kind === "inhibition" ? (isLarge ? 235 : 325) : isLarge ? 245 : 300))
          .strength((l) => (l.kind === "inhibition" ? 0.62 : isLarge ? 0.06 : 0.16)),
      )
      .force("charge", forceManyBody<SimNode>().strength(isLarge ? -160 : -360).distanceMax(isLarge ? 420 : 900))
      .force("center", forceCenter(cx, cy).strength(0.05))
      .force("x", forceX<SimNode>(cx).strength(isLarge ? 0.02 : 0.025))
      .force("y", forceY<SimNode>(cy).strength(isLarge ? 0.05 : 0.085))
      .force(
        "collide",
        forceCollide<SimNode>().radius(() => Math.hypot(nominalW, nominalH) / 2 + (isLarge ? 6 : 12)),
      )
      .alphaDecay(0.055);

    const warmup = isLarge ? (nTotal > 100 ? 16 : 26) : 45;
    sim.stop();
    for (let i = 0; i < warmup; i++) {
      sim.tick();
      resolveRectCollisionsQuadtree(nodes, getDim, padX, padY, isLarge ? 2 : 4);
    }
    resolveRectCollisionsQuadtree(nodes, getDim, padX, padY, 24);

    for (const n of nodes) {
      if (n.x !== undefined && n.y !== undefined) {
        posCacheRef.current.set(n.id, { x: n.x, y: n.y });
      }
    }

    sim.on("tick", () => {
      resolveRectCollisionsQuadtree(nodes, getDim, padX, padY, 2);
      syncDomPositions();
    });

    simRef.current = sim;
    simNodesRef.current = nodes;
    simLinksRef.current = links;
    setSimNodes(nodes);
    setSimLinks(links);
    userInteractedRef.current = false;

    const raf = requestAnimationFrame(() => {
      syncDomPositions();
      computeFit(nodes, rightInset);
    });

    return () => {
      cancelAnimationFrame(raf);
      sim.stop();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [topologyKey, isCompactDensity]);

  useEffect(() => {
    if (simNodes.length === 0 || userInteractedRef.current) return;
    computeFit(simNodes, rightInset);
  }, [rightInset, dimensions.width, dimensions.height, simNodes, computeFit]);

  // Adjacency for hover/selection highlighting
  const activeFocusId = hoveredId ?? selectedId;
  const connectedIds = useMemo(() => {
    const s = new Set<number>();
    if (activeFocusId == null) return s;
    s.add(activeFocusId);
    for (const l of simLinks) {
      if (l.sourceId === activeFocusId) s.add(l.targetId);
      if (l.targetId === activeFocusId) s.add(l.sourceId);
    }
    return s;
  }, [activeFocusId, simLinks]);

  const counts = useMemo(() => {
    const c = { guard: 0, sensor: 0, recipe: 0, principle: 0, lit: 0 };
    for (const n of data.nodes) {
      if (n.role === "guard") c.guard += 1;
      else if (n.role === "sensor") c.sensor += 1;
      else if (n.kind === "recipe") c.recipe += 1;
      else c.principle += 1;
      if (n.is_active) c.lit += 1;
    }
    return c;
  }, [data.nodes]);

  // Dynamic edge culling: above EDGE_CULL_THRESHOLD co-reading edges, hide static assoc lines until hover/recall
  const assocLinkCount = useMemo(
    () => simLinks.filter((l) => l.kind === "association").length,
    [simLinks],
  );
  const cullStaticAssoc = assocLinkCount > EDGE_CULL_THRESHOLD;

  // Viewport culling when rendering > VIEWPORT_CULL_THRESHOLD cards
  const visibleNodes = useMemo(() => {
    if (simNodes.length <= VIEWPORT_CULL_THRESHOLD) return simNodes;
    const { width, height } = dimensions;
    const overscan = 340 / Math.max(0.35, zoom);
    const halfW = width / (2 * Math.max(0.35, zoom));
    const halfH = height / (2 * Math.max(0.35, zoom));
    const viewCenterX = width / 2 - pan.x / Math.max(0.35, zoom);
    const viewCenterY = height / 2 - pan.y / Math.max(0.35, zoom);
    const x0 = viewCenterX - halfW - overscan;
    const x1 = viewCenterX + halfW + overscan;
    const y0 = viewCenterY - halfH - overscan;
    const y1 = viewCenterY + halfH + overscan;

    return simNodes.filter((sn) => {
      const live = nodeMap.get(sn.id);
      if (sn.id === selectedId || sn.id === hoveredId || live?.is_active) return true;
      const x = sn.x ?? 0;
      const y = sn.y ?? 0;
      return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    });
  }, [simNodes, dimensions, pan.x, pan.y, zoom, selectedId, hoveredId, nodeMap]);

  const visibleIdSet = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);

  const handleCanvasMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0) return;
      if ((e.target as HTMLElement).closest(".hg-node, .hg-controls, .hg-legend, .hg-back-btn")) return;
      isPanning.current = true;
      panStart.current = { x: e.clientX, y: e.clientY };
      panOrigin.current = { ...pan };
    },
    [pan],
  );

  const handleCanvasMouseMove = useCallback((e: React.MouseEvent) => {
    if (!isPanning.current) return;
    userInteractedRef.current = true;
    setPan({
      x: panOrigin.current.x + (e.clientX - panStart.current.x),
      y: panOrigin.current.y + (e.clientY - panStart.current.y),
    });
  }, []);

  const handleCanvasMouseUp = useCallback(
    (e: React.MouseEvent) => {
      if (isPanning.current) {
        const moved = Math.hypot(e.clientX - panStart.current.x, e.clientY - panStart.current.y);
        if (moved < 4) onClearSelection?.();
      }
      isPanning.current = false;
    },
    [onClearSelection],
  );

  const handleNodeMouseDown = useCallback(
    (e: React.MouseEvent, sn: SimNode) => {
      e.stopPropagation();
      const sim = simRef.current;
      if (!sim) return;

      const startTime = Date.now();
      const startX = e.clientX;
      const startY = e.clientY;
      const initX = sn.x ?? 0;
      const initY = sn.y ?? 0;
      let moved = false;

      const onMove = (ev: MouseEvent) => {
        const dx = (ev.clientX - startX) / zoom;
        const dy = (ev.clientY - startY) / zoom;
        if (!moved && Math.hypot(ev.clientX - startX, ev.clientY - startY) > 4) {
          moved = true;
          userInteractedRef.current = true;
          sim.alphaTarget(0.22).restart();
        }
        if (moved) {
          sn.fx = initX + dx;
          sn.fy = initY + dy;
        }
      };

      const onUp = (ev: MouseEvent) => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        dragCleanupRef.current = null;
        if (moved) {
          sim.alphaTarget(0);
          sn.fx = undefined;
          sn.fy = undefined;
        }
        const dist = Math.hypot(ev.clientX - startX, ev.clientY - startY);
        if (dist < 6 && Date.now() - startTime < 340) {
          const now = Date.now();
          const prev = lastClickRef.current;
          lastClickRef.current = { id: sn.id, at: now };
          if (prev && prev.id === sn.id && now - prev.at < 360) {
            onNodeDoubleClick?.(sn.id);
          } else {
            onNodeClick(sn.id);
          }
        }
      };

      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
      dragCleanupRef.current = () => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        sim.alphaTarget(0);
      };
    },
    [zoom, onNodeClick, onNodeDoubleClick],
  );

  useEffect(() => () => dragCleanupRef.current?.(), []);

  const controlsRight = inspectorOpen
    ? Math.min(inspectorWidth + 24, dimensions.width - 140)
    : 14;

  const simNodeById = useMemo(() => new Map(simNodes.map((sn) => [sn.id, sn])), [simNodes]);
  const liveLinkStatus = useMemo(() => {
    const m = new Map<string, string | null>();
    for (const l of data.links) {
      const s = typeof l.source === "object" ? l.source.id : l.source;
      const t = typeof l.target === "object" ? l.target.id : l.target;
      m.set(`${s}-${t}-${l.kind}`, l.status);
    }
    return m;
  }, [data.links]);

  return (
    <div
      ref={containerRef}
      className="studio-graph-stage"
      style={{
        backgroundPosition: `${pan.x + dimensions.width / 2}px ${pan.y + dimensions.height / 2}px`,
        backgroundSize: `${GRID_SIZE * zoom}px ${GRID_SIZE * zoom}px`,
      }}
      onMouseDown={handleCanvasMouseDown}
      onMouseMove={handleCanvasMouseMove}
      onMouseUp={handleCanvasMouseUp}
      onMouseLeave={handleCanvasMouseUp}
    >
      {activeClusterLabel && onExitCluster && (
        <button type="button" className="hg-back-btn" onClick={onExitCluster}>
          <ChevronLeft size={15} />
          <span>全部主题簇 / {activeClusterLabel} ({data.nodes.length})</span>
        </button>
      )}

      <div
        className="studio-graph-world"
        style={{
          transform: `translate(${Math.round(pan.x)}px, ${Math.round(pan.y)}px) scale(${zoom})`,
          transformOrigin: `${dimensions.width / 2}px ${dimensions.height / 2}px`,
        }}
      >
        {/* Curved Animated SVG Bezier Edges */}
        <svg ref={svgRef} className="studio-graph-svg" width={dimensions.width} height={dimensions.height}>
          <defs>
            <marker
              id="hg-arrow-guard"
              viewBox="0 0 10 7"
              refX="9"
              refY="3.5"
              markerWidth="8"
              markerHeight="6"
              orient="auto"
            >
              <polygon points="0 0, 10 3.5, 0 7" fill="var(--h-guard)" />
            </marker>
            <marker
              id="hg-arrow-ok"
              viewBox="0 0 10 7"
              refX="9"
              refY="3.5"
              markerWidth="8"
              markerHeight="6"
              orient="auto"
            >
              <polygon points="0 0, 10 3.5, 0 7" fill="var(--h-recipe)" />
            </marker>
          </defs>

          {simLinks.map((l, idx) => {
            if (!visibleIdSet.has(l.sourceId) && !visibleIdSet.has(l.targetId)) return null;
            const snA = simNodeById.get(l.sourceId);
            const snB = simNodeById.get(l.targetId);
            if (!snA || !snB) return null;

            const isIncident =
              activeFocusId != null &&
              (l.sourceId === activeFocusId || l.targetId === activeFocusId);
            const liveA = nodeMap.get(l.sourceId);
            const liveB = nodeMap.get(l.targetId);
            const bothLit = Boolean(liveA?.is_active && liveB?.is_active);
            const active = isIncident || bothLit;

            // Dynamic edge culling for dense graphs (>24 co-reading edges):
            // keep inhibition wires permanent, reveal co-reading streams on hover/selection/recall.
            if (l.kind === "association" && cullStaticAssoc && !active) return null;

            const elA = nodeElsRef.current.get(snA.id);
            const elB = nodeElsRef.current.get(snB.id);
            const geom = buildRectBezier(
              snA.x ?? 0,
              snA.y ?? 0,
              elA?.offsetWidth || nominalW,
              elA?.offsetHeight || nominalH,
              snB.x ?? 0,
              snB.y ?? 0,
              elB?.offsetWidth || nominalW,
              elB?.offsetHeight || nominalH,
              4,
            );
            const isDimmed = activeFocusId != null && !isIncident;

            if (l.kind === "inhibition") {
              const status = liveLinkStatus.get(`${l.sourceId}-${l.targetId}-inhibition`) ?? l.status;
              const released = status === "active";
              const label = released ? "已解除守卫" : "解除守卫";
              const pillW = released ? 68 : 58;
              const showPill = !isDimmed && (!isCompactLod || isIncident);
              return (
                <g key={`inh-${idx}`}>
                  <path
                    data-edge-idx={idx}
                    d={geom.d}
                    className={`hg-edge-inhibit ${released ? "is-released" : ""} ${isDimmed ? "is-dimmed" : ""}`}
                    markerEnd={released ? "url(#hg-arrow-ok)" : "url(#hg-arrow-guard)"}
                  />
                  {showPill && (
                    <g
                      data-pill-idx={idx}
                      transform={`translate(${geom.mx.toFixed(1)}, ${geom.my.toFixed(1)})`}
                    >
                      <rect
                        x={-pillW / 2}
                        y={-10}
                        width={pillW}
                        height={20}
                        className={`hg-edge-pill-bg ${released ? "is-released" : "is-guard"}`}
                      />
                      <text className={`hg-edge-pill-text ${released ? "is-released" : ""}`}>
                        {label}
                      </text>
                    </g>
                  )}
                </g>
              );
            }

            return (
              <g key={`assoc-${idx}`}>
                {active && <path data-edge-idx={idx} d={geom.d} className="hg-edge-track" />}
                <path
                  data-edge-idx={idx}
                  d={geom.d}
                  className={`hg-edge-base ${active ? "is-active" : ""} ${isDimmed ? "is-dimmed" : ""}`}
                />
              </g>
            );
          })}
        </svg>

        {/* Sleek Protein Studio Concept Cards (Full Card or Compact Pill by Semantic LOD) */}
        {visibleNodes.map((sn) => {
          const live = nodeMap.get(sn.id) ?? sn.node;
          const tone = resolveNodeTone(live.role, live.kind);
          const roleLabel = resolveNodeRoleLabel(live.role, live.kind);
          const isLit = Boolean(live.is_active);
          const isSelected = selectedId === live.id;
          const isDimmed =
            (activeFocusId != null && !connectedIds.has(live.id)) ||
            (activeFocusId == null && hasRecall && !isLit);
          const compact = isCompactLod;
          const el = nodeElsRef.current.get(sn.id);
          const w = el?.offsetWidth || (compact ? COMPACT_CARD_W : FULL_CARD_W);
          const h = el?.offsetHeight || (compact ? COMPACT_CARD_H : FULL_CARD_H);

          return (
            <div
              key={live.id}
              ref={(nodeEl) => {
                if (nodeEl) nodeElsRef.current.set(live.id, nodeEl);
                else nodeElsRef.current.delete(live.id);
              }}
              title={live.when_to_read ? `${live.name}\n${live.when_to_read}` : live.name}
              className={`hg-node kind-${tone} ${compact ? "is-compact" : ""} ${isLit ? "is-lit" : ""} ${isSelected ? "is-selected" : ""} ${isDimmed ? "is-dimmed" : ""}`}
              style={{
                transform: `translate(${Math.round((sn.x ?? 0) - w / 2)}px, ${Math.round((sn.y ?? 0) - h / 2)}px)`,
              }}
              onMouseDown={(e) => handleNodeMouseDown(e, sn)}
              onMouseEnter={() => setHoveredId(live.id)}
              onMouseLeave={() => setHoveredId((prev) => (prev === live.id ? null : prev))}
            >
              {compact ? (
                <div className="hg-compact-row">
                  <span className={`hg-node-icon tone-${tone}`}>
                    <NodeRoleIcon role={live.role} kind={live.kind} size={12} />
                  </span>
                  <span className="hg-node-name">{live.name}</span>
                  {live.recallScore != null ? (
                    <span className="hg-node-score">{live.recallScore.toFixed(2)}</span>
                  ) : live.target_id ? (
                    <span className="hg-node-target">{live.target_id}</span>
                  ) : null}
                </div>
              ) : (
                <>
                  <div className="hg-node-head">
                    <span className="hg-node-badge">
                      <span className={`hg-node-icon tone-${tone}`}>
                        <NodeRoleIcon role={live.role} kind={live.kind} size={13} />
                      </span>
                      <span className="hg-node-role">{roleLabel}</span>
                    </span>
                    {live.recallScore != null ? (
                      <span className="hg-node-score">{live.recallScore.toFixed(2)}</span>
                    ) : live.target_id ? (
                      <span className="hg-node-target">{live.target_id}</span>
                    ) : null}
                  </div>
                  <span className="hg-node-name">{live.name}</span>
                  {live.when_to_read && <p className="hg-node-desc">{live.when_to_read}</p>}
                </>
              )}
            </div>
          );
        })}
      </div>

      {/* Bottom-left unified Studio legend */}
      <div className="hg-legend">
        <span className="hg-lg-item">
          <Shield size={12} style={{ color: "var(--h-guard)" }} />
          <strong>{counts.guard}</strong> 守卫
        </span>
        <span className="hg-lg-item">
          <Radio size={12} style={{ color: "var(--h-sensor)" }} />
          <strong>{counts.sensor}</strong> 传感器
        </span>
        <span className="hg-lg-item">
          <Sparkles size={12} style={{ color: "var(--h-recipe)" }} />
          <strong>{counts.recipe}</strong> 配方
        </span>
        <span className="hg-lg-item">
          <BookOpen size={12} style={{ color: "var(--h-principle)" }} />
          <strong>{counts.principle}</strong> 原则/诊断
        </span>
        <span className="hg-lg-sep" aria-hidden="true" />
        <span className="hg-lg-item">
          <Activity size={12} style={{ color: "var(--h-primary)" }} />
          {cullStaticAssoc ? "高密裁剪 · 悬停显共读" : "悬停高亮相邻 · 双击邻域聚焦"}
        </span>
        {visibleNodes.length < simNodes.length && (
          <>
            <span className="hg-lg-sep" aria-hidden="true" />
            <span className="hg-lg-item">
              视口内 <strong>{visibleNodes.length}</strong> / {simNodes.length}
            </span>
          </>
        )}
        {counts.lit > 0 && (
          <>
            <span className="hg-lg-sep" aria-hidden="true" />
            <span className="hg-lg-item" style={{ color: "var(--h-primary)" }}>
              <strong>{counts.lit}</strong> 已点亮
            </span>
          </>
        )}
      </div>

      {/* Bottom-right zoom/fit controls */}
      <div className="hg-controls" style={{ right: controlsRight }}>
        <button
          type="button"
          title="放大"
          aria-label="放大"
          onClick={() => {
            userInteractedRef.current = true;
            setZoom((z) => Math.min(2.0, z * 1.2));
          }}
        >
          <Plus size={14} />
        </button>
        <button
          type="button"
          title="缩小"
          aria-label="缩小"
          onClick={() => {
            userInteractedRef.current = true;
            setZoom((z) => Math.max(0.32, z * 0.82));
          }}
        >
          <Minus size={14} />
        </button>
        <button
          type="button"
          title="重置居中"
          aria-label="重置居中"
          onClick={() => {
            userInteractedRef.current = false;
            computeFit(simNodes, rightInset);
          }}
        >
          <Maximize2 size={13} />
        </button>
      </div>
    </div>
  );
}

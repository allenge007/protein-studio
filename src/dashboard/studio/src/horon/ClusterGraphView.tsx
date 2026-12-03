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
import { Layers, Maximize2, Minus, Plus, Target } from "lucide-react";
import {
  resolveRectCollisionsQuadtree,
  type HoronClusterGraph,
  type HoronClusterLink,
  type HoronClusterNode,
} from "./graphScale";
import { buildRectBezier, NodeRoleIcon } from "./nodeMeta";

interface Props {
  graph: HoronClusterGraph;
  totalNodes: number;
  inspectorOpen: boolean;
  inspectorWidth: number;
  onDrillCluster: (clusterKey: string) => void;
}

interface SimClusterNode extends SimulationNodeDatum {
  key: string;
  cluster: HoronClusterNode;
}

interface SimClusterLink extends SimulationLinkDatum<SimClusterNode> {
  sourceKey: string;
  targetKey: string;
  link: HoronClusterLink;
}

const CLUSTER_W = 264;
const CLUSTER_H = 118;
const GRID_SIZE = 24;

export default function ClusterGraphView({
  graph,
  totalNodes,
  inspectorOpen,
  inspectorWidth,
  onDrillCluster,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const nodeElsRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const simRef = useRef<ReturnType<typeof forceSimulation<SimClusterNode>> | null>(null);
  const simNodesRef = useRef<SimClusterNode[]>([]);
  const simLinksRef = useRef<SimClusterLink[]>([]);
  const dragCleanupRef = useRef<(() => void) | null>(null);

  const [dimensions, setDimensions] = useState({ width: 1020, height: 580 });
  const dimsRef = useRef(dimensions);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [simNodes, setSimNodes] = useState<SimClusterNode[]>([]);
  const [simLinks, setSimLinks] = useState<SimClusterLink[]>([]);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const userInteractedRef = useRef(false);
  const isPanning = useRef(false);
  const panStart = useRef({ x: 0, y: 0 });
  const panOrigin = useRef({ x: 0, y: 0 });

  const rightInset = inspectorOpen ? Math.min(inspectorWidth + 16, dimensions.width * 0.48) : 0;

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

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      userInteractedRef.current = true;
      setZoom((z) => Math.max(0.45, Math.min(1.8, z - e.deltaY * 0.001)));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  const syncDomPositions = useCallback(() => {
    const nodes = simNodesRef.current;
    const links = simLinksRef.current;
    const byKey = new Map(nodes.map((n) => [n.key, n]));

    for (const n of nodes) {
      const el = nodeElsRef.current.get(n.key);
      if (!el) continue;
      const w = el.offsetWidth || CLUSTER_W;
      const h = el.offsetHeight || CLUSTER_H;
      el.style.transform = `translate(${Math.round((n.x ?? 0) - w / 2)}px, ${Math.round((n.y ?? 0) - h / 2)}px)`;
    }

    const svg = svgRef.current;
    if (!svg) return;
    links.forEach((l, idx) => {
      const a = byKey.get(l.sourceKey);
      const b = byKey.get(l.targetKey);
      if (!a || !b) return;
      const elA = nodeElsRef.current.get(a.key);
      const elB = nodeElsRef.current.get(b.key);
      const geom = buildRectBezier(
        a.x ?? 0,
        a.y ?? 0,
        elA?.offsetWidth || CLUSTER_W,
        elA?.offsetHeight || CLUSTER_H,
        b.x ?? 0,
        b.y ?? 0,
        elB?.offsetWidth || CLUSTER_W,
        elB?.offsetHeight || CLUSTER_H,
        5,
      );
      const pathEls = svg.querySelectorAll<SVGPathElement>(`[data-cedge="${idx}"]`);
      pathEls.forEach((p) => p.setAttribute("d", geom.d));
      const pillEl = svg.querySelector<SVGGElement>(`[data-cpill="${idx}"]`);
      if (pillEl) {
        pillEl.setAttribute("transform", `translate(${geom.mx.toFixed(1)}, ${geom.my.toFixed(1)})`);
      }
    });
  }, []);

  const computeFit = useCallback((nodes: SimClusterNode[], inset: number) => {
    const { width, height } = dimsRef.current;
    if (nodes.length === 0 || width <= 0 || height <= 0) return;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of nodes) {
      const el = nodeElsRef.current.get(n.key);
      const w = el?.offsetWidth || CLUSTER_W;
      const h = el?.offsetHeight || CLUSTER_H;
      minX = Math.min(minX, (n.x ?? width / 2) - w / 2);
      maxX = Math.max(maxX, (n.x ?? width / 2) + w / 2);
      minY = Math.min(minY, (n.y ?? height / 2) - h / 2);
      maxY = Math.max(maxY, (n.y ?? height / 2) + h / 2);
    }
    const visW = Math.max(280, width - inset);
    const padX = 48;
    const padY = 60;
    const fitZ = Math.max(
      0.52,
      Math.min(
        1.0,
        Math.min(
          (visW - padX * 2) / Math.max(140, maxX - minX),
          (height - padY * 2) / Math.max(120, maxY - minY),
        ),
      ),
    );
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    setZoom(fitZ);
    setPan({
      x: visW / 2 - width / 2 + (width / 2 - midX) * fitZ,
      y: (height - 16) / 2 - height / 2 + (height / 2 - midY) * fitZ,
    });
  }, []);

  const topologyKey = useMemo(
    () => graph.clusters.map((c) => `${c.key}:${c.count}:${c.litCount}`).join("|"),
    [graph.clusters],
  );

  useEffect(() => {
    const cx = dimsRef.current.width / 2;
    const cy = dimsRef.current.height / 2;
    const count = Math.max(1, graph.clusters.length);
    const cols = Math.min(4, Math.max(2, Math.ceil(Math.sqrt(count * 1.4))));

    const nodes: SimClusterNode[] = graph.clusters.map((c, idx) => {
      const row = Math.floor(idx / cols);
      const col = idx % cols;
      const rowCount = Math.min(cols, count - row * cols);
      const rows = Math.ceil(count / cols);
      return {
        key: c.key,
        cluster: c,
        x: cx + (col - (rowCount - 1) / 2) * (CLUSTER_W + 64),
        y: cy + (row - (rows - 1) / 2) * (CLUSTER_H + 54),
      };
    });

    const links: SimClusterLink[] = graph.links.map((l) => ({
      source: l.sourceKey,
      target: l.targetKey,
      sourceKey: l.sourceKey,
      targetKey: l.targetKey,
      link: l,
    }));

    const getDim = (n: SimClusterNode) => {
      const el = nodeElsRef.current.get(n.key);
      return el && el.offsetWidth > 0
        ? { w: el.offsetWidth, h: el.offsetHeight }
        : { w: CLUSTER_W, h: CLUSTER_H };
    };

    if (simRef.current) simRef.current.stop();
    const sim = forceSimulation<SimClusterNode>(nodes)
      .force(
        "link",
        forceLink<SimClusterNode, SimClusterLink>(links)
          .id((d) => d.key)
          .distance(330)
          .strength(0.12),
      )
      .force("charge", forceManyBody<SimClusterNode>().strength(-380))
      .force("center", forceCenter(cx, cy).strength(0.06))
      .force("x", forceX<SimClusterNode>(cx).strength(0.04))
      .force("y", forceY<SimClusterNode>(cy).strength(0.08))
      .force("collide", forceCollide<SimClusterNode>().radius(Math.hypot(CLUSTER_W, CLUSTER_H) / 2 + 12))
      .alphaDecay(0.06);

    sim.stop();
    for (let i = 0; i < 36; i++) {
      sim.tick();
      resolveRectCollisionsQuadtree(nodes, getDim, 28, 24, 3);
    }

    sim.on("tick", () => {
      resolveRectCollisionsQuadtree(nodes, getDim, 28, 24, 2);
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
  }, [topologyKey]);

  useEffect(() => {
    if (simNodes.length === 0 || userInteractedRef.current) return;
    computeFit(simNodes, rightInset);
  }, [rightInset, dimensions.width, dimensions.height, simNodes, computeFit]);

  const handleCanvasMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0) return;
      if ((e.target as HTMLElement).closest(".hg-cluster-node, .hg-controls, .hg-legend")) return;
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

  const handleCanvasMouseUp = useCallback(() => {
    isPanning.current = false;
  }, []);

  const handleClusterMouseDown = useCallback(
    (e: React.MouseEvent, sn: SimClusterNode) => {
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
        if (!moved && Math.hypot(ev.clientX - startX, ev.clientY - startY) > 5) {
          moved = true;
          userInteractedRef.current = true;
          sim.alphaTarget(0.2).restart();
        }
        if (moved) {
          sn.fx = initX + (ev.clientX - startX) / zoom;
          sn.fy = initY + (ev.clientY - startY) / zoom;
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
        if (Math.hypot(ev.clientX - startX, ev.clientY - startY) < 6 && Date.now() - startTime < 340) {
          onDrillCluster(sn.key);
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
    [zoom, onDrillCluster],
  );

  useEffect(() => () => dragCleanupRef.current?.(), []);

  const byKey = useMemo(() => new Map(simNodes.map((n) => [n.key, n])), [simNodes]);
  const controlsRight = inspectorOpen
    ? Math.min(inspectorWidth + 24, dimensions.width - 140)
    : 14;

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
      <div
        className="studio-graph-world"
        style={{
          transform: `translate(${Math.round(pan.x)}px, ${Math.round(pan.y)}px) scale(${zoom})`,
          transformOrigin: `${dimensions.width / 2}px ${dimensions.height / 2}px`,
        }}
      >
        <svg ref={svgRef} className="studio-graph-svg" width={dimensions.width} height={dimensions.height}>
          {simLinks.map((l, idx) => {
            const a = byKey.get(l.sourceKey);
            const b = byKey.get(l.targetKey);
            if (!a || !b) return null;
            const elA = nodeElsRef.current.get(a.key);
            const elB = nodeElsRef.current.get(b.key);
            const geom = buildRectBezier(
              a.x ?? 0,
              a.y ?? 0,
              elA?.offsetWidth || CLUSTER_W,
              elA?.offsetHeight || CLUSTER_H,
              b.x ?? 0,
              b.y ?? 0,
              elB?.offsetWidth || CLUSTER_W,
              elB?.offsetHeight || CLUSTER_H,
              5,
            );
            const isHover = hoveredKey != null && (l.sourceKey === hoveredKey || l.targetKey === hoveredKey);
            const isDim = hoveredKey != null && !isHover;
            const totalEdges = l.link.assocCount + l.link.inhibitionCount;
            const strokeWidth = Math.min(3.2, 1.3 + Math.log2(1 + totalEdges) * 0.45);
            return (
              <g key={`ce-${idx}`}>
                {(isHover || l.link.hasActive) && (
                  <path data-cedge={idx} d={geom.d} className="hg-edge-track" />
                )}
                <path
                  data-cedge={idx}
                  d={geom.d}
                  className={`hg-edge-base hg-cluster-edge ${isHover || l.link.hasActive ? "is-active" : ""} ${isDim ? "is-dimmed" : ""}`}
                  style={{ strokeWidth }}
                />
                {isHover && (
                  <g data-cpill={idx} transform={`translate(${geom.mx.toFixed(1)}, ${geom.my.toFixed(1)})`}>
                    <rect x={-34} y={-10} width={68} height={20} className="hg-edge-pill-bg" />
                    <text className="hg-edge-pill-text" style={{ fill: "var(--h-primary)" }}>
                      {totalEdges} 条关联
                    </text>
                  </g>
                )}
              </g>
            );
          })}
        </svg>

        {simNodes.map((sn) => {
          const c = sn.cluster;
          const el = nodeElsRef.current.get(sn.key);
          const w = el?.offsetWidth || CLUSTER_W;
          const h = el?.offsetHeight || CLUSTER_H;
          const isLit = c.litCount > 0;
          return (
            <div
              key={c.key}
              ref={(nodeEl) => {
                if (nodeEl) nodeElsRef.current.set(c.key, nodeEl);
                else nodeElsRef.current.delete(c.key);
              }}
              className={`hg-cluster-node kind-${c.tone} ${isLit ? "is-lit" : ""}`}
              style={{
                transform: `translate(${Math.round((sn.x ?? 0) - w / 2)}px, ${Math.round((sn.y ?? 0) - h / 2)}px)`,
              }}
              onMouseDown={(e) => handleClusterMouseDown(e, sn)}
              onMouseEnter={() => setHoveredKey(c.key)}
              onMouseLeave={() => setHoveredKey((prev) => (prev === c.key ? null : prev))}
            >
              <div className="hg-cluster-head">
                <span className="hg-node-badge">
                  <span className={`hg-node-icon tone-${c.tone}`}>
                    {c.targetId ? (
                      <Target size={13} />
                    ) : (
                      <NodeRoleIcon
                        role={c.counts.guard > 0 ? "guard" : "plain"}
                        kind={c.tone === "recipe" ? "recipe" : c.tone === "diag" ? "failure_sig" : "principle"}
                        size={13}
                      />
                    )}
                  </span>
                  <span className="hg-cluster-title">{c.label}</span>
                </span>
                <span className="hg-cluster-count">{c.count} 概念</span>
              </div>

              <div className="hg-cluster-stats">
                {c.counts.guard > 0 && <span>{c.counts.guard} 守卫</span>}
                {c.counts.sensor > 0 && <span>{c.counts.sensor} 传感器</span>}
                {c.counts.recipe > 0 && <span>{c.counts.recipe} 配方</span>}
                {c.counts.principle > 0 && <span>{c.counts.principle} 原则/诊断</span>}
                {isLit && (
                  <span className="hg-cluster-lit">
                    点亮 {c.litCount}
                    {c.topRecallScore != null ? ` · ${c.topRecallScore.toFixed(2)}` : ""}
                  </span>
                )}
              </div>

              <div className="hg-cluster-samples">
                {c.sampleNames.slice(0, 2).map((name) => (
                  <span key={name} className="hg-cluster-sample">
                    {name}
                  </span>
                ))}
                {c.count > 2 && <span className="hg-cluster-more">+{c.count - 2} 项 · 点击展开</span>}
              </div>
            </div>
          );
        })}
      </div>

      <div className="hg-legend">
        <span className="hg-lg-item">
          <Layers size={12} style={{ color: "var(--h-primary)" }} />
          <strong>{graph.clusters.length}</strong> 个主题簇 · 聚合 <strong>{totalNodes}</strong> 个概念
        </span>
        <span className="hg-lg-sep" aria-hidden="true" />
        <span className="hg-lg-item">点击任意簇卡片展开内部图谱 · 拖拽自由整理布局</span>
      </div>

      <div className="hg-controls" style={{ right: controlsRight }}>
        <button
          type="button"
          title="放大"
          aria-label="放大"
          onClick={() => {
            userInteractedRef.current = true;
            setZoom((z) => Math.min(1.8, z * 1.2));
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
            setZoom((z) => Math.max(0.45, z * 0.82));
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

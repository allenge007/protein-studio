import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronLeft, Maximize2, Minus, Plus } from "lucide-react";
import {
  formatBytes,
  stateLabel,
  type HoronNeighborhoodData,
  type Role,
} from "./adapter";
import {
  buildRectBezier,
  NodeRoleIcon,
  resolveNodeRoleLabel,
  resolveNodeTone,
} from "./nodeMeta";

interface Props {
  data: HoronNeighborhoodData;
  onNavigate: (id: number) => void;
  onInspect: (id: number) => void;
  onBack: () => void;
  rightInset?: number;
}

interface PlacedNode {
  id: number;
  name: string;
  when_to_read: string | null;
  role: Role;
  kind?: string;
  is_active: number;
  isFocal: boolean;
  isAssoc?: boolean;
  side?: "in" | "out" | "circuit";
  x: number;
  y: number;
}

interface PlacedEdge {
  sourceId: number;
  targetId: number;
  kind: "inhibition" | "assoc";
  released?: boolean;
  twoWay?: boolean;
  label?: string;
}

const GRID_SIZE = 24;
const FOCAL_W = 280;
const FOCAL_H = 122;
const CARD_W = 220;
const CARD_H = 88;

export default function DissectionView({
  data,
  onNavigate,
  onInspect,
  onBack,
  rightInset = 0,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const nodeElsRef = useRef<Map<number, HTMLDivElement>>(new Map());
  const [dimensions, setDimensions] = useState({ width: 1020, height: 600 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const isPanning = useRef(false);
  const panStart = useRef({ x: 0, y: 0 });
  const panOrigin = useRef({ x: 0, y: 0 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const sync = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setDimensions({ width: Math.round(rect.width), height: Math.round(rect.height) });
      }
    };
    sync();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const { width, height } = entries[0].contentRect;
      if (width > 0 && height > 0) {
        setDimensions({ width: Math.round(width), height: Math.round(height) });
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
      setZoom((z) => Math.max(0.5, Math.min(1.8, z - e.deltaY * 0.001)));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, []);

  // Deterministic clean 3-column + bottom-circuit architectural layout (zero chaos, zero overlap!)
  const { nodes, edges } = useMemo(() => {
    const cx = dimensions.width / 2;
    const cy = dimensions.height / 2;
    const focal = data.focal;

    const placed: PlacedNode[] = [
      {
        id: focal.id,
        name: focal.name,
        when_to_read: focal.when_to_read,
        role: focal.role,
        kind: focal.kind,
        is_active: focal.is_active,
        isFocal: true,
        x: cx,
        y: cy - (data.neighbors.length > 0 ? 32 : 0),
      },
    ];
    const shown = new Set<number>([focal.id]);
    const outEdges: PlacedEdge[] = [];

    // Circuit neighbors cleanly aligned below focal card
    const circuitSpacing = 250;
    data.neighbors.forEach((n, idx) => {
      if (shown.has(n.id)) return;
      shown.add(n.id);
      const offsetX = (idx - (data.neighbors.length - 1) / 2) * circuitSpacing;
      placed.push({
        id: n.id,
        name: n.name,
        when_to_read: n.when_to_read,
        role: n.role,
        is_active: n.is_active,
        isFocal: false,
        side: "circuit",
        x: cx + offsetX,
        y: cy + 160,
      });
    });

    for (const l of data.internal_links) {
      outEdges.push({
        sourceId: l.source,
        targetId: l.target,
        kind: "inhibition",
        released: l.status === "confirmed",
        label: l.relation_name,
      });
    }

    // Co-reading flow: left = incoming ("读前常读"), right = outgoing ("读后常去")
    const outgoing = (focal.suggested_next ?? []).filter((t) => !shown.has(t.concept_id)).slice(0, 4);
    const outIds = new Set(outgoing.map((t) => t.concept_id));
    const inIds = new Set((data.incoming ?? []).map((t) => t.concept_id));
    const incoming = (data.incoming ?? [])
      .filter((t) => !shown.has(t.concept_id) && !outIds.has(t.concept_id))
      .slice(0, 4);

    const rowGap = 112;
    const colOffset = 330;
    const focalY = placed[0].y;

    incoming.forEach((t, i) => {
      const y = focalY + (i - (incoming.length - 1) / 2) * rowGap;
      placed.push({
        id: t.concept_id,
        name: t.concept_name,
        when_to_read: t.when_to_read ?? null,
        role: t.role ?? "plain",
        is_active: t.is_active ?? 0,
        isFocal: false,
        isAssoc: true,
        side: "in",
        x: cx - colOffset,
        y,
      });
      outEdges.push({ sourceId: t.concept_id, targetId: focal.id, kind: "assoc" });
    });

    outgoing.forEach((t, i) => {
      const y = focalY + (i - (outgoing.length - 1) / 2) * rowGap;
      placed.push({
        id: t.concept_id,
        name: t.concept_name,
        when_to_read: t.when_to_read ?? null,
        role: t.role ?? "plain",
        is_active: t.is_active ?? 0,
        isFocal: false,
        isAssoc: true,
        side: "out",
        x: cx + colOffset,
        y,
      });
      outEdges.push({
        sourceId: focal.id,
        targetId: t.concept_id,
        kind: "assoc",
        twoWay: inIds.has(t.concept_id),
      });
    });

    return { nodes: placed, edges: outEdges };
  }, [data, dimensions.width, dimensions.height]);

  // Auto-fit cleanly into the visible pane left of InspectorSidebar
  const fitAll = useCallback(() => {
    const { width, height } = dimensions;
    if (nodes.length === 0 || width <= 0 || height <= 0) return;
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const n of nodes) {
      const w = n.isFocal ? FOCAL_W : CARD_W;
      const h = n.isFocal ? FOCAL_H : CARD_H;
      minX = Math.min(minX, n.x - w / 2);
      maxX = Math.max(maxX, n.x + w / 2);
      minY = Math.min(minY, n.y - h / 2);
      maxY = Math.max(maxY, n.y + h / 2);
    }
    const visW = Math.max(280, width - rightInset);
    const padX = 48;
    const padY = 66;
    const fitZ = Math.max(
      0.55,
      Math.min(1, Math.min((visW - padX * 2) / Math.max(120, maxX - minX), (height - padY * 2) / Math.max(100, maxY - minY))),
    );
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    setZoom(fitZ);
    setPan({
      x: visW / 2 - width / 2 + (width / 2 - midX) * fitZ,
      y: height / 2 - height / 2 + (height / 2 - midY) * fitZ,
    });
  }, [nodes, dimensions, rightInset]);

  useEffect(() => {
    fitAll();
  }, [fitAll, data.focal.id]);

  const byId = useMemo(() => new Map(nodes.map((n) => [n.id, n])), [nodes]);

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0) return;
      if ((e.target as HTMLElement).closest(".hg-node, .hg-back-btn, .hg-controls")) return;
      isPanning.current = true;
      panStart.current = { x: e.clientX, y: e.clientY };
      panOrigin.current = { ...pan };
    },
    [pan],
  );

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (!isPanning.current) return;
    setPan({
      x: panOrigin.current.x + (e.clientX - panStart.current.x),
      y: panOrigin.current.y + (e.clientY - panStart.current.y),
    });
  }, []);

  const handleMouseUp = useCallback(() => {
    isPanning.current = false;
  }, []);

  const controlsRight = rightInset > 0 ? Math.min(rightInset + 16, dimensions.width - 140) : 14;

  return (
    <div
      ref={containerRef}
      className="studio-graph-stage"
      style={{
        backgroundPosition: `${pan.x + dimensions.width / 2}px ${pan.y + dimensions.height / 2}px`,
        backgroundSize: `${GRID_SIZE * zoom}px ${GRID_SIZE * zoom}px`,
      }}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
    >
      <button type="button" className="hg-back-btn" onClick={onBack}>
        <ChevronLeft size={15} />
        <span>返回全局图谱</span>
      </button>

      <div
        className="studio-graph-world"
        style={{
          transform: `translate(${Math.round(pan.x)}px, ${Math.round(pan.y)}px) scale(${zoom})`,
          transformOrigin: `${dimensions.width / 2}px ${dimensions.height / 2}px`,
        }}
      >
        <svg className="studio-graph-svg" width={dimensions.width} height={dimensions.height}>
          <defs>
            <marker
              id="ds-arrow-primary"
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="8"
              markerHeight="8"
              orient="auto-start-reverse"
            >
              <path
                d="M1 1.5 8.5 5 1 8.5"
                fill="none"
                stroke="var(--h-primary)"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </marker>
            <marker
              id="ds-arrow-guard"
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
              id="ds-arrow-ok"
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

          {edges.map((e, i) => {
            const a = byId.get(e.sourceId);
            const b = byId.get(e.targetId);
            if (!a || !b) return null;
            const elA = nodeElsRef.current.get(a.id);
            const elB = nodeElsRef.current.get(b.id);
            const geom = buildRectBezier(
              a.x,
              a.y,
              elA?.offsetWidth || (a.isFocal ? FOCAL_W : CARD_W),
              elA?.offsetHeight || (a.isFocal ? FOCAL_H : CARD_H),
              b.x,
              b.y,
              elB?.offsetWidth || (b.isFocal ? FOCAL_W : CARD_W),
              elB?.offsetHeight || (b.isFocal ? FOCAL_H : CARD_H),
              5,
            );
            if (e.kind === "inhibition") {
              const pillW = e.released ? 68 : 58;
              return (
                <g key={i}>
                  <path
                    d={geom.d}
                    className={`hg-edge-inhibit ${e.released ? "is-released" : ""}`}
                    markerEnd={e.released ? "url(#ds-arrow-ok)" : "url(#ds-arrow-guard)"}
                  />
                  {e.label && (
                    <g transform={`translate(${geom.mx.toFixed(1)}, ${geom.my.toFixed(1)})`}>
                      <rect
                        x={-pillW / 2}
                        y={-10}
                        width={pillW}
                        height={20}
                        className={`hg-edge-pill-bg ${e.released ? "is-released" : "is-guard"}`}
                      />
                      <text className={`hg-edge-pill-text ${e.released ? "is-released" : ""}`}>
                        {e.label}
                      </text>
                    </g>
                  )}
                </g>
              );
            }
            return (
              <g key={i}>
                <path d={geom.d} className="hg-edge-track" />
                <path
                  d={geom.d}
                  className="hg-edge-base is-active"
                  markerEnd="url(#ds-arrow-primary)"
                  markerStart={e.twoWay ? "url(#ds-arrow-primary)" : undefined}
                />
              </g>
            );
          })}
        </svg>

        {nodes.map((n) => {
          const tone = resolveNodeTone(n.role, n.kind);
          const roleLabel = resolveNodeRoleLabel(n.role, n.kind);
          const el = nodeElsRef.current.get(n.id);
          const w = el?.offsetWidth || (n.isFocal ? FOCAL_W : CARD_W);
          const h = el?.offsetHeight || (n.isFocal ? FOCAL_H : CARD_H);
          const isLit = Boolean(n.is_active);
          return (
            <div
              key={n.id}
              ref={(nodeEl) => {
                if (nodeEl) nodeElsRef.current.set(n.id, nodeEl);
                else nodeElsRef.current.delete(n.id);
              }}
              className={`hg-node kind-${tone} ${n.isFocal ? "is-focal" : ""} ${n.isAssoc ? "is-assoc" : ""} ${isLit ? "is-lit" : ""}`}
              style={{
                transform: `translate(${Math.round(n.x - w / 2)}px, ${Math.round(n.y - h / 2)}px)`,
              }}
              onClick={(e) => {
                e.stopPropagation();
                if (n.isFocal) onInspect(n.id);
                else onNavigate(n.id);
              }}
            >
              <div className="hg-node-head">
                <span className="hg-node-badge">
                  <span className={`hg-node-icon tone-${tone}`}>
                    <NodeRoleIcon role={n.role} kind={n.kind} size={13} />
                  </span>
                  <span className="hg-node-role">
                    {roleLabel}
                    {n.role !== "plain" ? ` · ${stateLabel(n.role, n.is_active)}` : ""}
                  </span>
                </span>
                {n.isFocal && data.focal.byte_size > 0 && (
                  <span className="hg-node-target">{formatBytes(data.focal.byte_size)}</span>
                )}
              </div>
              <span className="hg-node-name">{n.name}</span>
              {n.when_to_read && <p className="hg-node-desc">{n.when_to_read}</p>}
            </div>
          );
        })}
      </div>

      <div className="hg-flow-hint">
        <span>左侧：读前常读</span>
        <span>·</span>
        <span>下方：神经抑制回路</span>
        <span>·</span>
        <span>右侧：读后常去（点击任意邻居跳转）</span>
      </div>

      <div className="hg-controls" style={{ right: controlsRight }}>
        <button
          type="button"
          title="放大"
          aria-label="放大"
          onClick={() => setZoom((z) => Math.min(1.8, z * 1.18))}
        >
          <Plus size={14} />
        </button>
        <button
          type="button"
          title="缩小"
          aria-label="缩小"
          onClick={() => setZoom((z) => Math.max(0.5, z * 0.84))}
        >
          <Minus size={14} />
        </button>
        <button type="button" title="重置居中" aria-label="重置居中" onClick={fitAll}>
          <Maximize2 size={13} />
        </button>
      </div>
    </div>
  );
}

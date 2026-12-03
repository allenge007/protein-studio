import { useLayoutEffect, useRef, useState, type RefObject } from "react";

export type EdgeTone = "active" | "waiting" | "guide";

export interface TopoEdge {
  id: string;
  d: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  label: string;
  tone: EdgeTone;
  dimmed?: boolean;
}

export interface TargetActivity {
  activeArms: number;
  runningJobs: number;
  queuedJobs: number;
  genRunning: number;
  genQueued: number;
  evalRunning: number;
  evalQueued: number;
  hasGuard?: boolean;
  hasPredictions?: boolean;
  hasL0?: boolean;
}

/** Precise port-to-port SVG Bezier routing for the Pi-Native vNext system topology. */
export function TopologyLinks({
  canvas,
  zoom,
  focusedTarget,
  targetActivity,
}: {
  canvas: RefObject<HTMLDivElement | null>;
  zoom: number;
  focusedTarget?: string;
  targetActivity: Record<string, TargetActivity>;
}) {
  const [graph, setGraph] = useState<{ w: number; h: number; edges: TopoEdge[] }>({
    w: 1,
    h: 1,
    edges: [],
  });
  const lastSig = useRef("");

  useLayoutEffect(() => {
    const root = canvas.current;
    if (!root) return;
    let raf = 0;

    const draw = () => {
      const box = root.getBoundingClientRect();
      if (!box.width || !box.height) return;
      const w = Math.max(1, root.offsetWidth || Math.round(box.width / zoom));
      const h = Math.max(1, root.offsetHeight || Math.round(box.height / zoom));
      const next: TopoEdge[] = [];

      const portCenter = (el: Element | null, side: "left" | "right") => {
        if (!el) return null;
        const r = el.getBoundingClientRect();
        const isPort = el.hasAttribute("data-port-out") || el.hasAttribute("data-port-in");
        const x = isPort
          ? (r.left + r.width / 2 - box.left) / zoom
          : ((side === "right" ? r.right : r.left) - box.left) / zoom;
        const y = (r.top + r.height / 2 - box.top) / zoom;
        return { x, y };
      };

      const addEdge = (
        fromEl: Element | null,
        toEl: Element | null,
        id: string,
        label: string,
        tone: EdgeTone,
        dimmed = false,
      ) => {
        const a = portCenter(fromEl, "right");
        const b = portCenter(toEl, "left");
        if (!a || !b) return;
        const span = Math.abs(b.x - a.x);
        const dx = Math.max(28, span * 0.46);
        next.push({
          id,
          label,
          tone,
          dimmed,
          x1: a.x,
          y1: a.y,
          x2: b.x,
          y2: b.y,
          d: `M ${a.x.toFixed(1)} ${a.y.toFixed(1)} C ${(a.x + dx).toFixed(1)} ${a.y.toFixed(1)}, ${(b.x - dx).toFixed(1)} ${b.y.toFixed(1)}, ${b.x.toFixed(1)} ${b.y.toFixed(1)}`,
        });
      };

      const portOut = (key: string) => root.querySelector(`[data-port-out="${key}"]`);
      const portIn = (key: string) => root.querySelector(`[data-port-in="${key}"]`);

      for (const node of root.querySelectorAll("[data-target-node]")) {
        const tid = node.getAttribute("data-target-node") || "";
        const act = targetActivity[tid] || {
          activeArms: 0,
          runningJobs: 0,
          queuedJobs: 0,
          genRunning: 0,
          genQueued: 0,
          evalRunning: 0,
          evalQueued: 0,
        };
        const isDimmed = Boolean(focusedTarget && focusedTarget !== tid);
        const inPort = portIn(tid) || node;
        const outPort = portOut(tid) || node;

        // Left -> Target edges
        if (act.runningJobs > 0) {
          addEdge(portOut("worker"), inPort, `worker-run-${tid}`, `Worker 正在执行 ${tid}`, "active", isDimmed);
        } else if (act.queuedJobs > 0) {
          addEdge(portOut("worker"), inPort, `worker-wait-${tid}`, `${tid} 有 ${act.queuedJobs} 项排队作业`, "waiting", isDimmed);
        }

        if (act.activeArms > 0) {
          addEdge(
            portOut("flywheel"),
            inPort,
            `flywheel-${tid}`,
            `双引擎精修臂 (${act.activeArms}) → ${tid}`,
            focusedTarget === tid ? "active" : "guide",
            isDimmed,
          );
        }

        if (act.hasGuard) {
          addEdge(
            portOut("memory"),
            inPort,
            `mem-guard-${tid}`,
            `Horon Guard 实时守护 ${tid}`,
            focusedTarget === tid ? "active" : "waiting",
            isDimmed,
          );
        }

        if (focusedTarget === tid) {
          addEdge(portOut("pi"), inPort, `pi-${tid}`, `Pi MCP 调度 ${tid}`, "guide", false);
        }

        // Target -> Compute-Hub GPU sub-stages (generation/optimization vs locked referee evaluation)
        if (act.genRunning > 0) {
          addEdge(
            outPort,
            portIn("compute-gen"),
            `gen-run-${tid}`,
            `${tid} 正在 Compute-Hub GPU 运行生成与优化 (${act.genRunning}R)`,
            "active",
            isDimmed,
          );
        } else if (act.genQueued > 0) {
          addEdge(
            outPort,
            portIn("compute-gen"),
            `gen-wait-${tid}`,
            `${tid} 等待 GPU 生成与优化 (${act.genQueued}Q)`,
            "waiting",
            isDimmed,
          );
        }

        if (act.evalRunning > 0) {
          addEdge(
            outPort,
            portIn("compute-eval"),
            `eval-run-${tid}`,
            `${tid} 正在 Compute-Hub GPU 运行 ESMFold2 官方裁判 (${act.evalRunning}R)`,
            "active",
            isDimmed,
          );
        } else if (act.evalQueued > 0) {
          addEdge(
            outPort,
            portIn("compute-eval"),
            `eval-wait-${tid}`,
            `${tid} 等待 ESMFold2 官方裁判评价 (${act.evalQueued}Q)`,
            "waiting",
            isDimmed,
          );
        }

        // Target -> Deterministic Gate & L0 Storage sink
        if (act.hasL0 || act.hasPredictions) {
          addEdge(
            outPort,
            portIn("storage"),
            `store-${tid}`,
            `${tid} 经 G0–G3 门禁复核并沉淀至 L0 存储`,
            focusedTarget === tid ? "active" : "guide",
            isDimmed,
          );
        }
      }

      const sig = `${w}x${h}:${next.map((e) => `${e.id}:${e.tone}:${e.dimmed ? 1 : 0}:${e.d}`).join("|")}`;
      if (sig !== lastSig.current) {
        lastSig.current = sig;
        setGraph({ w, h, edges: next });
      }
    };

    const schedule = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    };

    schedule();
    const ro = new ResizeObserver(schedule);
    ro.observe(root);
    window.addEventListener("resize", schedule);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener("resize", schedule);
    };
  }, [canvas, zoom, focusedTarget, targetActivity]);

  return (
    <svg
      className="topology-links"
      width={graph.w}
      height={graph.h}
      viewBox={`0 0 ${graph.w} ${graph.h}`}
      aria-hidden="true"
    >
      {graph.edges.map((e) => (
        <g key={e.id} className={`topo-edge tone-${e.tone}${e.dimmed ? " dimmed" : ""}`}>
          <title>{e.label}</title>
          {e.tone === "active" && <path className="topo-edge-track" d={e.d} />}
          <path className="topo-edge-line" d={e.d} />
          {e.tone !== "guide" && (
            <>
              <circle className="topo-edge-dot" cx={e.x1} cy={e.y1} r="2.6" />
              <circle className="topo-edge-dot" cx={e.x2} cy={e.y2} r="2.6" />
            </>
          )}
        </g>
      ))}
    </svg>
  );
}

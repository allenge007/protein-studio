import { Activity, BookOpen, Radio, Shield, Sparkles, Zap } from "lucide-react";
import type { Role } from "./adapter";

export type NodeTone = "guard" | "sensor" | "trigger" | "recipe" | "principle" | "diag";

export function resolveNodeTone(role?: Role, kind?: string): NodeTone {
  if (role === "guard") return "guard";
  if (role === "sensor") return "sensor";
  if (role === "trigger") return "trigger";
  if (kind === "recipe") return "recipe";
  if (kind === "failure_sig") return "diag";
  return "principle";
}

export function resolveNodeRoleLabel(role?: Role, kind?: string): string {
  if (role === "guard") return "工具守卫";
  if (role === "sensor") return "传感器";
  if (role === "trigger") return "策略触发器";
  if (kind === "recipe") return "精修配方";
  if (kind === "failure_sig") return "故障诊断";
  if (kind === "principle") return "科研原则";
  return "记忆概念";
}

export function NodeRoleIcon({
  role,
  kind,
  size = 13,
}: {
  role?: Role;
  kind?: string;
  size?: number;
}) {
  if (role === "trigger") return <Zap size={size} />;
  const tone = resolveNodeTone(role, kind);
  if (tone === "guard") return <Shield size={size} />;
  if (tone === "sensor") return <Radio size={size} />;
  if (tone === "recipe") return <Sparkles size={size} />;
  if (tone === "diag") return <Activity size={size} />;
  return <BookOpen size={size} />;
}

/** Computes a smooth cubic Bezier curve between the border edges of two rectangular cards. */
export function buildRectBezier(
  sx: number,
  sy: number,
  sw: number,
  sh: number,
  tx: number,
  ty: number,
  tw: number,
  th: number,
  pad = 4,
): { d: string; mx: number; my: number; x1: number; y1: number; x2: number; y2: number } {
  const dx = tx - sx;
  const dy = ty - sy;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) {
    return { d: `M ${sx} ${sy} L ${tx} ${ty}`, mx: sx, my: sy, x1: sx, y1: sy, x2: tx, y2: ty };
  }

  const clip = (w: number, h: number) => {
    const tx0 = Math.abs(dx) > 0.01 ? (w / 2 + pad) / Math.abs(dx) : Infinity;
    const ty0 = Math.abs(dy) > 0.01 ? (h / 2 + pad) / Math.abs(dy) : Infinity;
    return Math.min(tx0, ty0);
  };

  const ts = clip(sw, sh);
  const tt = clip(tw, th);
  const x1 = sx + dx * ts;
  const y1 = sy + dy * ts;
  const x2 = tx - dx * tt;
  const y2 = ty - dy * tt;

  const spanX = x2 - x1;
  const spanY = y2 - y1;
  let c1x: number;
  let c1y: number;
  let c2x: number;
  let c2y: number;

  if (Math.abs(spanX) >= Math.abs(spanY)) {
    const bend = Math.max(36, Math.abs(spanX) * 0.42);
    const dir = spanX >= 0 ? 1 : -1;
    c1x = x1 + dir * bend;
    c1y = y1;
    c2x = x2 - dir * bend;
    c2y = y2;
  } else {
    const bend = Math.max(32, Math.abs(spanY) * 0.42);
    const dir = spanY >= 0 ? 1 : -1;
    c1x = x1;
    c1y = y1 + dir * bend;
    c2x = x2;
    c2y = y2 - dir * bend;
  }

  // Exact cubic Bezier midpoint at t = 0.5
  const mx = 0.125 * x1 + 0.375 * c1x + 0.375 * c2x + 0.125 * x2;
  const my = 0.125 * y1 + 0.375 * c1y + 0.375 * c2y + 0.125 * y2;

  return {
    d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`,
    mx,
    my,
    x1,
    y1,
    x2,
    y2,
  };
}

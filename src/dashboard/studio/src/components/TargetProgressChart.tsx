import { useMemo, useState } from "react";
import type { ProgressScatterPoint, TargetProgressRow } from "../api";
import { fmtDelta, fmtRelativeAgo, fmtScore, fmtTime } from "../domain";
import { Empty, Tag } from "../ui";

const ENGINE_COLORS: Record<string, string> = {
  PARTIAL_DIFFUSION: "#2563eb",
  BREADTH_DE_NOVO: "#8b5cf6",
  LOCAL_CDR_EVOLVE: "#059669",
  POINT_POLISH: "#d97706",
  BINDCRAFT2_DESIGN: "#ec4899",
  PPIFLOW_GEN: "#06b6d4",
  SEED: "#64748b",
};

function engineColor(mode?: string): string {
  return (mode && ENGINE_COLORS[mode]) || "#64748b";
}

function shortTimeTick(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(5, 16);
  return `${String(d.getMonth() + 1).padStart(2, "0")}/${String(d.getDate()).padStart(2, "0")} ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

export function TargetProgressChart({
  progress,
  onPickSequence,
}: {
  progress: TargetProgressRow | null | undefined;
  onPickSequence?: (seqKey: string, candidateId?: string) => void;
}) {
  const [hovered, setHovered] = useState<{
    seq_key: string;
    candidate_id?: string;
    score: number;
    ts: string;
    is_floor: boolean;
    n_seeds: number;
    engine_mode?: string;
    arm_id?: string;
  } | null>(null);

  const chart = useMemo(() => {
    if (!progress) return null;
    const stair = progress.window_staircase?.length ? progress.window_staircase : progress.staircase || [];
    const scatter: ProgressScatterPoint[] = progress.scatter_points || [];
    const allTs: number[] = [];
    const allVals: number[] = [];

    for (const p of stair) {
      const t = new Date(p.ts).getTime();
      if (!Number.isNaN(t)) allTs.push(t);
      if (Number.isFinite(p.floor)) allVals.push(p.floor);
    }
    for (const p of scatter) {
      const t = new Date(p.ts).getTime();
      if (!Number.isNaN(t)) allTs.push(t);
      if (Number.isFinite(p.score)) allVals.push(p.score);
    }
    if (progress.ctrl_ipsae_min != null && Number.isFinite(progress.ctrl_ipsae_min)) {
      allVals.push(progress.ctrl_ipsae_min);
    }
    if (!allTs.length || !allVals.length) return null;

    const minT = Math.min(...allTs);
    const maxT = Math.max(...allTs, minT + 60_000);
    const rawMinY = Math.min(...allVals);
    const rawMaxY = Math.max(...allVals);
    const padY = Math.max(0.03, (rawMaxY - rawMinY) * 0.14);
    const minY = Math.max(0, Math.floor((rawMinY - padY) * 20) / 20);
    const maxY = Math.min(1.0, Math.ceil((rawMaxY + padY) * 20) / 20);
    const spanT = Math.max(1, maxT - minT);
    const spanY = Math.max(0.05, maxY - minY);

    const W = 760;
    const H = 196;
    const ml = 46;
    const mr = 16;
    const mt = 14;
    const mb = 26;
    const pw = W - ml - mr;
    const ph = H - mt - mb;

    const xOf = (tsMs: number) => ml + ((tsMs - minT) / spanT) * pw;
    const yOf = (val: number) => mt + (1 - (val - minY) / spanY) * ph;

    // Build SVG step path for 5-seed Floor staircase
    const stairCoords = stair
      .map((p) => ({ ...p, ms: new Date(p.ts).getTime() }))
      .filter((p) => !Number.isNaN(p.ms))
      .sort((a, b) => a.ms - b.ms);

    let stepPath = "";
    for (let i = 0; i < stairCoords.length; i++) {
      const cx = xOf(stairCoords[i].ms);
      const cy = yOf(stairCoords[i].floor);
      if (i === 0) {
        stepPath = `M ${cx.toFixed(1)} ${cy.toFixed(1)}`;
      } else {
        const prevY = yOf(stairCoords[i - 1].floor);
        stepPath += ` L ${cx.toFixed(1)} ${prevY.toFixed(1)} L ${cx.toFixed(1)} ${cy.toFixed(1)}`;
      }
    }

    const yTicks = [minY, minY + spanY * 0.5, maxY].map((v) => ({
      val: v,
      y: yOf(v),
    }));
    const xTicks = [minT, minT + spanT * 0.5, maxT].map((ms) => ({
      label: shortTimeTick(new Date(ms).toISOString()),
      x: xOf(ms),
    }));

    return {
      W,
      H,
      ml,
      mr,
      mt,
      mb,
      pw,
      ph,
      xOf,
      yOf,
      stepPath,
      stairCoords,
      scatter,
      yTicks,
      xTicks,
      ctrlY: progress.ctrl_ipsae_min != null ? yOf(progress.ctrl_ipsae_min) : null,
    };
  }, [progress]);

  if (!progress) return <Empty loading>正在计算 5-seed Floor 进展阶梯…</Empty>;
  if (!chart) return <Empty>当前时间窗口内暂无带时间戳的官方评分记录</Empty>;

  const usedEngines = Array.from(
    new Set([
      ...(progress.scatter_points || []).map((p) => p.engine_mode),
      ...(progress.staircase || []).map((p) => p.engine_mode).filter(Boolean) as string[],
    ]),
  ).slice(0, 6);

  return (
    <div className="fw-progress-chart-wrap">
      <div className="fw-progress-chart-bar">
        <div className="fw-progress-chart-kpis">
          <Tag status={progress.status} />
          <span className="mono">
            当前 5s Floor <strong>{fmtScore(progress.best_floor_now)}</strong>
          </span>
          <span className="mono fw-muted">
            窗口 Δ <strong>{fmtDelta(progress.delta)}</strong>
          </span>
          <span className="mono fw-muted">
            窗口评价 <strong>{progress.window_evals}</strong> · 新 5s 验证{" "}
            <strong>+{progress.new_verified_5seed}</strong>
          </span>
          {progress.last_improvement_at && (
            <span className="mono fw-muted">
              最近刷新 {fmtRelativeAgo(progress.last_improvement_at)}
            </span>
          )}
        </div>
        <div className="fw-progress-legend">
          <span className="fw-leg-item">
            <i className="fw-leg-step" /> 5-seed Floor 阶梯
          </span>
          <span className="fw-leg-item">
            <i className="fw-leg-dot is-solid" /> 5s 实心
          </span>
          <span className="fw-leg-item">
            <i className="fw-leg-dot is-hollow" /> 1s 初筛
          </span>
          {usedEngines.map((em) => (
            <span key={em} className="fw-leg-item mono">
              <i style={{ background: engineColor(em) }} /> {em}
            </span>
          ))}
        </div>
      </div>

      <svg
        className="fw-progress-svg"
        viewBox={`0 0 ${chart.W} ${chart.H}`}
        role="img"
        aria-label={`${progress.target_id} 5-seed Floor 进展曲线`}
      >
        {/* Horizontal grid & Y labels */}
        {chart.yTicks.map((t) => (
          <g key={t.val.toFixed(3)}>
            <line
              x1={chart.ml}
              x2={chart.W - chart.mr}
              y1={t.y}
              y2={t.y}
              className="fw-chart-grid"
            />
            <text x={chart.ml - 6} y={t.y + 3.5} textAnchor="end" className="fw-chart-axis">
              {t.val.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Natural control dashed line */}
        {chart.ctrlY != null && progress.ctrl_ipsae_min != null && (
          <g>
            <line
              x1={chart.ml}
              x2={chart.W - chart.mr}
              y1={chart.ctrlY}
              y2={chart.ctrlY}
              className="fw-chart-ctrl"
            />
            <text
              x={chart.W - chart.mr - 4}
              y={chart.ctrlY - 4}
              textAnchor="end"
              className="fw-chart-ctrl-label"
            >
              天然对照 {progress.ctrl_ipsae_min.toFixed(3)}
            </text>
          </g>
        )}

        {/* Scatter points (1-seed hollow, 5-seed solid) */}
        {chart.scatter.map((pt, i) => {
          const ms = new Date(pt.ts).getTime();
          if (Number.isNaN(ms)) return null;
          const cx = chart.xOf(ms);
          const cy = chart.yOf(pt.score);
          const color = engineColor(pt.engine_mode);
          return (
            <circle
              key={`${pt.seq_key}-${i}`}
              cx={cx}
              cy={cy}
              r={pt.is_floor ? 3.8 : 2.7}
              fill={pt.is_floor ? color : "transparent"}
              stroke={color}
              strokeWidth={pt.is_floor ? 1.2 : 1.1}
              fillOpacity={pt.is_floor ? 0.85 : 0}
              strokeOpacity={pt.is_floor ? 0.95 : 0.55}
              style={{ cursor: onPickSequence ? "pointer" : "default" }}
              onMouseEnter={() => setHovered(pt)}
              onMouseLeave={() => setHovered(null)}
              onClick={() => onPickSequence?.(pt.seq_key, pt.candidate_id)}
            />
          );
        })}

        {/* 5-seed Floor step line */}
        {chart.stepPath && <path d={chart.stepPath} className="fw-chart-stair" />}

        {/* Highlighted Floor changepoint markers */}
        {chart.stairCoords
          .filter((p) => !p.baseline && !p.terminal && p.seq_key)
          .map((p, idx) => {
            const cx = chart.xOf(p.ms);
            const cy = chart.yOf(p.floor);
            return (
              <circle
                key={`step-${p.seq_key}-${idx}`}
                cx={cx}
                cy={cy}
                r={4.6}
                className="fw-chart-champ-dot"
                style={{ cursor: onPickSequence ? "pointer" : "default" }}
                onMouseEnter={() =>
                  setHovered({
                    seq_key: p.seq_key!,
                    candidate_id: p.candidate_id,
                    score: p.floor,
                    ts: p.ts,
                    is_floor: true,
                    n_seeds: 5,
                    engine_mode: p.engine_mode,
                    arm_id: p.arm_id,
                  })
                }
                onMouseLeave={() => setHovered(null)}
                onClick={() => p.seq_key && onPickSequence?.(p.seq_key, p.candidate_id)}
              />
            );
          })}

        {/* X ticks */}
        {chart.xTicks.map((t, i) => (
          <text
            key={i}
            x={t.x}
            y={chart.H - 6}
            textAnchor={i === 0 ? "start" : i === chart.xTicks.length - 1 ? "end" : "middle"}
            className="fw-chart-axis"
          >
            {t.label}
          </text>
        ))}
      </svg>

      <div className="fw-progress-hover-readout mono">
        {hovered ? (
          <>
            <strong>
              {hovered.seq_key} · {hovered.is_floor ? "5-seed Floor" : `${hovered.n_seeds}s 初筛`}{" "}
              {fmtScore(hovered.score)}
            </strong>
            <span>
              {hovered.engine_mode || "—"} · {hovered.arm_id || "—"} · {fmtTime(hovered.ts)}
              {onPickSequence ? "（点击定位该序列）" : ""}
            </span>
          </>
        ) : (
          <span className="fw-muted">
            悬停散点或阶梯拐点查看序列详情；仅 5-seed 官方复核序列计入绿色 Floor 阶梯线（单 seed 噪声不计入有效提升）。
          </span>
        )}
      </div>
    </div>
  );
}

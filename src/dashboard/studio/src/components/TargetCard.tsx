import type { TargetProgressRow, TargetSummary } from "../api";
import { fmtDelta, fmtRelativeAgo, fmtScore } from "../domain";
import { Tag } from "../ui";

export function TargetCard({
  target,
  progress,
  active = false,
  onClick,
}: {
  target: TargetSummary;
  progress?: TargetProgressRow;
  active?: boolean;
  onClick: () => void;
}) {
  const floorVal = progress?.best_floor_now ?? target.best_floor;
  const delta = progress?.delta;
  const noiseBand = progress?.noise_band ?? 0.008;
  const isBreakthrough = typeof delta === "number" && delta > noiseBand;
  const isClimbing = typeof delta === "number" && delta > 1e-6 && !isBreakthrough;

  return (
    <button
      type="button"
      className={"target-card" + (active ? " active" : "")}
      onClick={onClick}
    >
      <div className="target-card-head">
        <strong>{target.target_id}</strong>
        <div className="target-card-badges">
          <Tag color="neutral">{target.molecule_type}</Tag>
          {progress && <Tag status={progress.status} />}
        </div>
      </div>

      <div className="target-card-score-row">
        <div className="target-card-score">
          <span>5-seed Floor</span>
          <strong className="mono">{fmtScore(floorVal)}</strong>
        </div>
        {delta !== undefined && delta !== null && (
          <span
            className={
              "fw-delta-pill mono" +
              (isBreakthrough ? " is-up" : isClimbing ? " is-climb" : " is-flat")
            }
            title={`窗口内 Floor 变化（噪声带 ±${noiseBand}）`}
          >
            {isBreakthrough || isClimbing ? `▲ ${fmtDelta(delta)}` : fmtDelta(delta)}
          </span>
        )}
      </div>

      <div className="target-card-meta">
        <span>
          最佳单 seed <b className="mono">{fmtScore(target.best_single)}</b>
        </span>
        <span>
          对照倍数{" "}
          <b className="mono">
            {target.ctrl_ratio ? `${target.ctrl_ratio.toFixed(2)}×` : "—"}
          </b>
        </span>
      </div>

      <div className="target-card-foot">
        <span className="mono" style={{ whiteSpace: "nowrap" }}>
          {target.unique_sequences ?? target.candidates} 序 · {target.with_cif ?? 0} 3D
        </span>
        <span className="mono" style={{ whiteSpace: "nowrap" }}>
          {progress?.last_improvement_at
            ? `刷新 ${fmtRelativeAgo(progress.last_improvement_at)}`
            : `活跃臂 ${target.active_arms}`}
        </span>
      </div>
    </button>
  );
}

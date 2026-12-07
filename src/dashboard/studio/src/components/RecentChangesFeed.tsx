import { ArrowUpRight, Bot, GitCommitHorizontal, Sparkles, Trophy } from "lucide-react";
import type { ChangeEventRow } from "../api";
import { fmtRelativeAgo, fmtTime } from "../domain";
import { Empty, Tag } from "../ui";

const KIND_META: Record<
  ChangeEventRow["kind"],
  { label: string; color: string; Icon: typeof Trophy }
> = {
  BREAKTHROUGH: { label: "Floor 刷新", color: "green", Icon: Trophy },
  RSI_EVENT: { label: "RSI 自适应", color: "blue", Icon: Sparkles },
  REVIEW: { label: "Horon 审阅", color: "amber", Icon: GitCommitHorizontal },
  DIRECTOR_RUN: { label: "Director 巡检", color: "neutral", Icon: Bot },
};

export function RecentChangesFeed({
  events,
  loading,
  onSelectTarget,
  onOpenMemory,
  onOpenCluster,
}: {
  events: ChangeEventRow[];
  loading?: boolean;
  onSelectTarget: (targetId: string, candidateOrSeqKey?: string) => void;
  onOpenMemory: () => void;
  onOpenCluster: () => void;
}) {
  if (loading && !events.length) {
    return <Empty loading>正在汇聚近期关键变化…</Empty>;
  }
  if (!events.length) {
    return <Empty>当前时间窗口内暂无 Floor 刷新、策略调整或审阅事件</Empty>;
  }

  return (
    <div className="fw-changes-list" role="list">
      {events.slice(0, 14).map((ev) => {
        const meta = KIND_META[ev.kind] || KIND_META.DIRECTOR_RUN;
        const Icon = meta.Icon;
        const handleClick = () => {
          if (ev.target_id) {
            onSelectTarget(ev.target_id, ev.seq_key || undefined);
          } else if (ev.kind === "REVIEW") {
            onOpenMemory();
          } else {
            onOpenCluster();
          }
        };
        return (
          <button
            key={ev.id}
            type="button"
            role="listitem"
            className="fw-change-row"
            onClick={handleClick}
          >
            <span className={`fw-change-icon is-${meta.color}`}>
              <Icon size={13} />
            </span>
            <div className="fw-change-body">
              <div className="fw-change-top">
                <Tag color={meta.color}>{meta.label}</Tag>
                {ev.target_id && <Tag color="blue">{ev.target_id}</Tag>}
                <strong className="fw-change-title">{ev.title}</strong>
              </div>
              {ev.detail && <div className="fw-change-detail mono">{ev.detail}</div>}
            </div>
            <div className="fw-change-time mono" title={fmtTime(ev.occurred_at)}>
              <span>{fmtRelativeAgo(ev.occurred_at)}</span>
              <ArrowUpRight size={12} />
            </div>
          </button>
        );
      })}
    </div>
  );
}

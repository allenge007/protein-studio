export type Obj = Record<string, any>;

const STATUS_LABELS: Record<string, string> = {
  ACTIVE: "运行中",
  PAUSED: "已暂停",
  CONVERGED: "已收敛",
  RETIRED: "已退役",
  QUEUED: "排队中",
  RUNNING: "执行中",
  SUCCEEDED: "已完成",
  FAILED: "失败",
  BLOCKED: "已阻断",
  FREE: "空闲",
  PARTIAL: "可共享",
  BUSY: "繁忙",
  DISK_HOLD: "磁盘熔断",
  PASS: "通过",
  FAIL: "未通过",
  HOLD: "挂起",
  HEALTHY: "健康",
  L0_KEEP: "L0 留档",
  AUDIT_ONLY: "仅审计",
  guard: "Guard 守卫",
  sensor: "Sensor 传感",
  trigger: "Trigger 触发",
  plain: "Concept 概念",
  block: "硬阻断",
  warn: "软告警",
  allow: "放行",
  FIRED: "已激发",
  APPROVED: "已提交",
  ROLLED_BACK: "已回滚",
  REJECTED: "已驳回",
  PENDING_REVIEW: "待审阅",
  COMMITTED: "已合入",
  OPEN: "待处理",
  DONE: "已完成",
};

const STATUS_TONES: Record<string, string> = {
  ACTIVE: "green",
  SUCCEEDED: "green",
  FREE: "green",
  PASS: "green",
  HEALTHY: "green",
  L0_KEEP: "green",
  allow: "green",
  APPROVED: "green",
  COMMITTED: "green",
  DONE: "green",
  RUNNING: "blue",
  CONVERGED: "blue",
  PARTIAL: "blue",
  plain: "blue",
  sensor: "blue",
  trigger: "blue",
  FIRED: "blue",
  QUEUED: "amber",
  PAUSED: "amber",
  HOLD: "amber",
  warn: "amber",
  PENDING_REVIEW: "amber",
  OPEN: "amber",
  FAILED: "red",
  BLOCKED: "red",
  FAIL: "red",
  DISK_HOLD: "red",
  BUSY: "red",
  ROLLED_BACK: "red",
  REJECTED: "red",
  guard: "amber",
  block: "amber",
};

export function statusText(status?: string | null): string {
  if (!status) return "—";
  return STATUS_LABELS[status] || status;
}

export function tone(status?: string | null): string {
  if (!status) return "neutral";
  return STATUS_TONES[status] || "neutral";
}

export function fmtScore(v: number | null | undefined, digits = 4): string {
  return typeof v === "number" && Number.isFinite(v) ? v.toFixed(digits) : "—";
}

export function fmtTime(iso?: string | null): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function shortJobKind(kind?: string | null): string {
  const map: Record<string, string> = {
    RFD4_PARTIAL_GEN: "RFD4 局部微扰",
    PROTEINMPNN_DESIGN: "ProteinMPNN 逆折叠",
    ESMFOLD2_SCORE: "ESMFold2 官方评测",
    STABILITY_5SEED: "5-Seed Floor 复核",
    LOCAL_CDR_EVOLVE: "局部 CDR 精修",
  };
  return (kind && map[kind]) || kind || "GPU 任务";
}

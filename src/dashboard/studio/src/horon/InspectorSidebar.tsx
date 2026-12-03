import React, { useCallback, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  formatBytes,
  OVERSIZE_BYTES,
  stateLabel,
  type HoronConceptDetail,
  type Role,
} from "./adapter";

interface Props {
  concept: HoronConceptDetail | null;
  open: boolean;
  showFocusButton?: boolean;
  onFocusDissection?: (id: number) => void;
  onClose: () => void;
  onNavigate: (id: number) => void;
  onOpenWiki?: (path: string) => void;
  onWidthChange?: (width: number) => void;
}

const INSPECTOR_MIN_W = 300;
const INSPECTOR_MAX_W = 680;
const INSPECTOR_DEFAULT_W = 380;
const INSPECTOR_WIDTH_KEY = "horon:inspector-width";

function maxInspectorWidth(): number {
  if (typeof window === "undefined") return INSPECTOR_DEFAULT_W;
  return Math.max(INSPECTOR_MIN_W, Math.min(INSPECTOR_MAX_W, window.innerWidth - 300));
}

function loadInspectorWidth(): number {
  try {
    const raw = localStorage.getItem(INSPECTOR_WIDTH_KEY);
    const v = raw == null ? NaN : Number(raw);
    if (Number.isFinite(v)) {
      return Math.min(maxInspectorWidth(), Math.max(INSPECTOR_MIN_W, v));
    }
  } catch {
    // ignore storage errors
  }
  return INSPECTOR_DEFAULT_W;
}

const ROLE_NAME: Record<Role, string> = {
  plain: "记忆概念",
  sensor: "传感器 (Sensor)",
  logic: "逻辑门 (Logic)",
  guard: "工具守卫 (Guard)",
  trigger: "策略触发器 (Trigger)",
};

const KIND_NAME: Record<string, string> = {
  guardrail: "工程护栏",
  recipe: "精修配方",
  principle: "科研原则",
  failure_sig: "故障诊断",
};

const EVENT_TEXT: Record<string, string> = {
  user_message: "用户消息",
  model_message: "Agent 输出",
  tool_call: "工具调用前",
  tool_result: "工具返回后",
  rsi_tick: "RSI 生理信号",
  failure_burst: "失败模式突发",
  arm_stagnant: "Arm 收敛停滞",
};

export default function InspectorSidebar({
  concept,
  open,
  showFocusButton,
  onFocusDissection,
  onClose,
  onNavigate,
  onOpenWiki,
  onWidthChange,
}: Props) {
  const [width, setWidth] = useState(loadInspectorWidth);
  const widthRef = useRef(width);
  const draggingRef = useRef(false);

  useEffect(() => {
    onWidthChange?.(open ? width : 0);
  }, [width, open, onWidthChange]);

  const onDragMove = useCallback((e: MouseEvent) => {
    if (!draggingRef.current) return;
    const next = Math.min(
      maxInspectorWidth(),
      Math.max(INSPECTOR_MIN_W, window.innerWidth - e.clientX - 24),
    );
    widthRef.current = next;
    setWidth(next);
  }, []);

  const stopDrag = useCallback(() => {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    document.body.style.cursor = "";
    window.removeEventListener("mousemove", onDragMove);
    window.removeEventListener("mouseup", stopDrag);
    try {
      localStorage.setItem(INSPECTOR_WIDTH_KEY, String(widthRef.current));
    } catch {
      // ignore
    }
  }, [onDragMove]);

  const startDrag = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      draggingRef.current = true;
      document.body.style.cursor = "ew-resize";
      window.addEventListener("mousemove", onDragMove);
      window.addEventListener("mouseup", stopDrag);
    },
    [onDragMove, stopDrag],
  );

  const resetWidth = useCallback(() => {
    widthRef.current = INSPECTOR_DEFAULT_W;
    setWidth(INSPECTOR_DEFAULT_W);
    try {
      localStorage.removeItem(INSPECTOR_WIDTH_KEY);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    return () => {
      window.removeEventListener("mousemove", onDragMove);
      window.removeEventListener("mouseup", stopDrag);
    };
  }, [onDragMove, stopDrag]);

  if (!concept) return null;

  const isCircuit = concept.role !== "plain";
  const tooLong = concept.byte_size >= OVERSIZE_BYTES;
  const maxWeight = Math.max(1e-6, ...concept.suggested_next.map((s) => s.weight));

  return (
    <aside className={`inspector ${open ? "open" : ""}`} style={{ width }} aria-label="概念详情">
      <div
        className="inspector-resize-handle"
        onMouseDown={startDrag}
        onDoubleClick={resetWidth}
        title="拖动调整宽度，双击还原"
      />
      <div className="inspector-header">
        <div className="inspector-title-group">
          <h2 className="inspector-title">{concept.display_title || concept.name}</h2>
          <div className="inspector-meta">
            <span className="mono" style={{ opacity: 0.85 }}>{concept.name}</span>
            <span className={`meta-role kind-${concept.role}`}>{ROLE_NAME[concept.role]}</span>
            <span>{KIND_NAME[concept.kind] ?? concept.kind}</span>
            {isCircuit && (
              <span className={`meta-state ${concept.is_active ? "is-lit" : ""}`}>
                <span className="meta-lamp" aria-hidden="true" />
                {stateLabel(concept.role, concept.is_active)}
              </span>
            )}
            {concept.recallScore != null && (
              <span className="meta-state is-lit">
                <span className="meta-lamp" aria-hidden="true" />
                召回 {concept.recallScore.toFixed(2)}
              </span>
            )}
            {concept.target_id && <span>靶点 {concept.target_id}</span>}
            {Boolean(concept.pending_approval) && (
              <span className="meta-too-long">待人工批准</span>
            )}
            {concept.byte_size > 0 && (
              <span className={tooLong ? "meta-too-long" : undefined}>
                {formatBytes(concept.byte_size)}
              </span>
            )}
            <span>#{concept.id}</span>
          </div>
        </div>
        <div className="inspector-header-actions">
          {showFocusButton && onFocusDissection && (
            <button
              type="button"
              className="inspector-focus-btn"
              onClick={() => onFocusDissection(concept.id)}
            >
              邻域聚焦
            </button>
          )}
          <button type="button" className="inspector-close" onClick={onClose} aria-label="关闭详情">
            <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
              <path
                d="m4 4 8 8M12 4l-8 8"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
            </svg>
          </button>
        </div>
      </div>

      <div className="inspector-body">
        {concept.when_to_read && (
          <div className="inspector-section">
            <h3 className="section-label">何时阅读 (When to read)</h3>
            <div className="field-content inspector-when-to-read">{concept.when_to_read}</div>
          </div>
        )}

        {concept.tags.length > 0 && (
          <div className="inspector-section">
            <h3 className="section-label">标签 (Tags)</h3>
            <div className="chip-list">
              {concept.tags.map((t) => (
                <span key={t} className="chip chip-tag">
                  #{t}
                </span>
              ))}
            </div>
          </div>
        )}

        {concept.sensor_hooks.length > 0 && (
          <div className="inspector-section">
            <h3 className="section-label">传感器监听 (Listens for)</h3>
            <div className="hook-list">
              {concept.sensor_hooks.map((h) => (
                <div key={h.id} className="hook-card">
                  <div className="hook-event">
                    <span className="event-type">{EVENT_TEXT[h.event_type] ?? h.event_type}</span>
                    {h.tool && <code className="hook-tool">{h.tool}</code>}
                  </div>
                  <div className="hook-pattern">
                    <span className="field-label">匹配模式</span>
                    <code>{h.match_pattern}</code>
                  </div>
                  {h.jev_questions.map((q, i) => (
                    <div key={i} className="hook-pattern">
                      <span className="field-label">
                        JEV 语义确认{h.jev_threshold != null ? ` (≥ ${h.jev_threshold})` : ""}
                      </span>
                      <span>{q}</span>
                    </div>
                  ))}
                </div>
              ))}
            </div>
          </div>
        )}

        {concept.kb_path && (
          <div className="inspector-section">
            <h3 className="section-label">关联科研知识库 (Obsidian Vault)</h3>
            <div className="chip-list">
              {onOpenWiki ? (
                <button
                  type="button"
                  className="chip chip-link chip-chain"
                  onClick={() => onOpenWiki(concept.kb_path!)}
                >
                  📖 {concept.kb_path}
                </button>
              ) : (
                <code className="hook-tool">{concept.kb_path}</code>
              )}
            </div>
          </div>
        )}

        {concept.policy_trigger && (
          <div className="inspector-section">
            <h3 className="section-label">RSI 策略触发器 (Policy Trigger)</h3>
            <div className="hook-list">
              <div className="hook-card">
                <div className="hook-event">
                  <code className="hook-tool">{concept.policy_trigger.action_type}</code>
                  <span className="field-label" style={{ marginBottom: 0 }}>
                    冷却 {concept.policy_trigger.cooldown_hours}h ·{" "}
                    {concept.policy_trigger.requires_approval ? "高杠杆预审" : "有界自动提交"}
                  </span>
                </div>
                <div className="hook-pattern">
                  <span className="field-label">动作载荷</span>
                  <code>{JSON.stringify(concept.policy_trigger.action_payload)}</code>
                </div>
              </div>
            </div>
          </div>
        )}

        {concept.tool_guards.length > 0 && (
          <div className="inspector-section">
            <h3 className="section-label">工具守卫 (Blocks until lit)</h3>
            <div className="hook-list">
              {concept.tool_guards.map((g) => (
                <div key={g.id} className="hook-card">
                  <div className="hook-event">
                    <code className="hook-tool">{g.tool}</code>
                    <span className="field-label" style={{ marginBottom: 0 }}>
                      {g.action === "block" ? "前置拦截 (block)" : "软告警 (warn)"}
                    </span>
                  </div>
                  {g.args_pattern && (
                    <div className="hook-pattern">
                      <span className="field-label">参数匹配规则</span>
                      <code>{g.args_pattern}</code>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}

        {(concept.inhibitions.length > 0 || concept.inhibiting.length > 0) && (
          <div className="inspector-section">
            {concept.inhibitions.length > 0 && (
              <div style={{ marginBottom: concept.inhibiting.length > 0 ? 12 : 0 }}>
                <h3 className="section-label">由以下传感器点亮后放行 (Held off by)</h3>
                <div className="chip-list">
                  {concept.inhibitions.map((inh) => (
                    <button
                      key={inh.inhibitor_concept_id}
                      type="button"
                      className="chip chip-link chip-chain"
                      onClick={() => onNavigate(inh.inhibitor_concept_id)}
                      title={inh.inhibitor_name ?? undefined}
                    >
                      {inh.inhibitor_title || inh.inhibitor_name || `#${inh.inhibitor_concept_id}`}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {concept.inhibiting.length > 0 && (
              <div>
                <h3 className="section-label">点亮后可放行守卫 (Holds off)</h3>
                <div className="chip-list">
                  {concept.inhibiting.map((inh) => (
                    <button
                      key={inh.target_concept_id}
                      type="button"
                      className="chip chip-link chip-danger"
                      onClick={() => onNavigate(inh.target_concept_id)}
                      title={inh.target_name ?? undefined}
                    >
                      {inh.target_title || inh.target_name || `#${inh.target_concept_id}`}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {concept.content && (
          <div className="inspector-section">
            <h3 className="section-label">经验与规则正文 (Note)</h3>
            <div className="field-content md-content">
              <ReactMarkdown remarkPlugins={[[remarkGfm, { singleTilde: false }]]}>
                {concept.content}
              </ReactMarkdown>
            </div>
          </div>
        )}

        {concept.suggested_next.length > 0 && (
          <div className="inspector-section">
            <h3 className="section-label">读完常接着读 (Often read next)</h3>
            <div className="suggestion-list">
              {concept.suggested_next.map((s) => (
                <button
                  key={s.concept_id}
                  type="button"
                  className="suggestion-item"
                  title={`${s.when_to_read ? s.when_to_read + "\n" : ""}权重 ${s.weight.toFixed(2)}`}
                  onClick={() => onNavigate(s.concept_id)}
                >
                  <span className="suggestion-name">{s.display_title || s.concept_name}</span>
                  <span className="suggestion-bar" aria-hidden="true">
                    <span style={{ width: `${Math.max(10, (s.weight / maxWeight) * 100)}%` }} />
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="inspector-section">
          <div className="inspector-stats">
            <span>
              读取 <strong>{concept.hit_count}</strong>
            </span>
            <span>
              正向增益 <strong>{concept.help_count}</strong>
            </span>
            <span>
              守卫拦截 <strong>{concept.block_count}</strong>
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
}

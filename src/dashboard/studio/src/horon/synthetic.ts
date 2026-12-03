import type { MemoryConcept, MemoryOverview } from "../api";

const TARGETS = ["EGFR", "TFR1", "GLP1R", "IL7RA", "TNFR1", "PDL1", "CD3E"];

/**
 * Deterministic synthetic MemoryOverview generator for stress-testing
 * 50..300+ Horon concepts (Vitest benchmarks & `?demo_nodes=N` preview).
 */
export function generateSyntheticMemory(count = 120): MemoryOverview {
  const concepts: MemoryConcept[] = [];
  const transitions: MemoryOverview["transitions"] = [];
  const inhibitions: MemoryOverview["inhibitions"] = [];

  for (let i = 1; i <= count; i++) {
    const targetId = i % 5 === 0 ? null : TARGETS[(i - 1) % TARGETS.length];
    const mod = i % 8;
    const isSensor = mod === 1;
    const isGuard = mod === 2;
    const kind = isSensor || isGuard
      ? "guardrail"
      : mod === 3 || mod === 4
        ? "recipe"
        : mod === 5 || mod === 6
          ? "failure_sig"
          : "principle";
    const role = isSensor ? "sensor" : isGuard ? "guard" : "plain";
    const prefix = isSensor
      ? "sensor"
      : isGuard
        ? "guard"
        : kind === "recipe"
          ? "recipe"
          : kind === "failure_sig"
            ? "diag"
            : "principle";
    const scopeSlug = (targetId ?? "global").toLowerCase();
    const name = `${prefix}_${scopeSlug}_rule_${String(i).padStart(3, "0")}`;

    concepts.push({
      id: i,
      name,
      kind,
      role,
      target_id: targetId,
      when_to_read: targetId
        ? `针对 ${targetId} 执行第 ${Math.ceil(i / 7)} 轮设计或排查高 PAE / 显存异常时阅读`
        : `通用科研流程调参、早停判定或防漏斗偏置复核前阅读 (#${i})`,
      content: `自动沉淀的可执行经验节点 #${i}（作用域: ${targetId ?? "通用"}，类别: ${kind}）。`,
      status: "active",
      is_active: 0,
      hit_count: (i * 3) % 19,
      help_count: (i * 2) % 9,
      fail_count: i % 3,
      block_count: isGuard ? i % 5 : 0,
      tags: [scopeSlug, kind, role],
      evidence: {},
      suggested_next: [],
      tool_guard: isGuard
        ? { tool: "submit_batch", args_pattern: targetId ?? ".*", action: "block" }
        : undefined,
      sensor_hook: isSensor
        ? {
            event_type: "tool_result",
            tool: "inspect_vram",
            match_pattern: targetId ?? "ok",
          }
        : undefined,
      updated_at: "2026-12-03T02:00:00Z",
    });

    // Pair every sensor (mod 1) with its immediately following guard (mod 2)
    if (isGuard && i > 1) {
      const prev = concepts[i - 2];
      inhibitions.push({
        sensor_concept_id: prev.id,
        sensor_name: prev.name,
        sensor_active: 0,
        guard_concept_id: i,
        guard_name: name,
      });
    }
  }

  // Deterministic co-reading transitions (intra-cluster + cross-cluster bridges)
  const byId = new Map(concepts.map((c) => [c.id, c]));
  const addEdge = (fromId: number, toId: number, weight: number) => {
    const a = byId.get(fromId);
    const b = byId.get(toId);
    if (!a || !b || fromId === toId) return;
    transitions.push({
      from_concept_id: fromId,
      from_name: a.name,
      to_concept_id: toId,
      to_name: b.name,
      weight,
    });
    a.suggested_next.push({ id: toId, name: b.name, weight });
  };

  for (let i = 1; i <= count; i++) {
    if (i + 7 <= count) addEdge(i, i + 7, 2.2);
    if (i % 3 === 0 && i + 1 <= count) addEdge(i, i + 1, 1.5);
    if (i % 11 === 0 && i + 5 <= count) addEdge(i, i + 5, 1.8);
  }

  return {
    db_path: ":synthetic:",
    counts: {
      total: count,
      active: count,
      retired: 0,
      active_guards: concepts.filter((c) => c.role === "guard").length,
      active_sensors: concepts.filter((c) => c.role === "sensor").length,
      total_hits: 0,
      total_helps: 0,
      total_blocks: 0,
      transition_edges: transitions.length,
    },
    concepts,
    transitions,
    inhibitions,
    recent_hook_events: [],
    jev: {
      enabled: true,
      base_url: "http://127.0.0.1:8000/v1",
      model: "typesafe/jev-preview",
      protocol: "decisions",
      source: "synthetic_stress",
    },
  };
}

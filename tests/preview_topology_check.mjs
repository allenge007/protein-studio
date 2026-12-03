import assert from "node:assert/strict";
import {
  topologyProjection,
  leaderActivity,
  renderTopology,
  isActiveGpuTask,
} from "../src/ui/preview/topology.js";
const now = Date.parse("2026-11-12T08:00:00Z");
const state = {
  runs: {
    a: { run_uid: "a", target_id: "EGFR", campaign: "c" },
    b: { run_uid: "b", target_id: "TL1A", campaign: "c" },
    other: { run_uid: "other", target_id: "OTHER", campaign: "other" },
  },
  runtime: {
    agent_capacity: {
      worker_keys: ["a:R"],
      model_routing: { gateways: { group: { active: 1, max_parallel: 2 } } },
    },
  },
  tasks: {},
};
state.tasks = {
  a: {
    key: "a:R",
    run_uid: "a",
    task_id: "R",
    stage: "R",
    status: "RUNNING",
    activity: "agent",
    branch_id: "x",
    model_route: { quota_group: "group" },
  },
  b: {
    key: "b:S5",
    run_uid: "b",
    task_id: "S5",
    stage: "S5",
    status: "RUNNING",
    activity: "gpu",
    job: {
      status: "RUNNING",
      plan: { allocation: { host: "node", gpu_index: 0 } },
    },
  },
  old: {
    key: "a:old",
    run_uid: "a",
    status: "SUCCEEDED",
    stage: "S5",
    job: { status: "SUCCEEDED" },
    finished_at: "2026-11-10T08:00:00Z",
  },
  recent: {
    key: "a:recent",
    run_uid: "a",
    status: "SUCCEEDED",
    stage: "S4",
    finished_at: "2026-11-12T07:00:00Z",
  },
  waiting: {
    key: "a:waiting",
    run_uid: "a",
    task_id: "WAIT",
    stage: "S1",
    status: "WAITING_INPUTS",
    branch_id: null,
  },
  other: {
    key: "other:task",
    run_uid: "other",
    status: "RUNNING",
    stage: "S0",
  },
};
const brain = {
  campaign: "c",
  targets: ["TL1A", "EGFR"],
  status: "ACTIVE",
  activity: "idle",
  latest_turn: { status: "DECIDED" },
  coordinator: { activity: "idle" },
};
const p = topologyProjection(state, brain, { now });
assert.deepEqual(p.targets, ["TL1A", "EGFR"]);
assert.equal(p.tasks.length, 3);
assert.equal(p.agents.length, 1);
assert.equal(p.jobs.length, 1);
assert.equal(
  isActiveGpuTask({
    ...state.tasks.b,
    job: { ...state.tasks.b.job, status: "SUCCEEDED" },
  }),
  false,
);
assert.equal(isActiveGpuTask({ ...state.tasks.b, activity: "agent" }), false);
assert.equal(p.recent.length, 1);
assert.equal(
  topologyProjection(state, brain, { target: "EGFR", branch: "__unknown", now })
    .tasks.length,
  1,
);
assert.equal(
  topologyProjection(state, brain, { target: "EGFR", branch: "x", now }).tasks
    .length,
  1,
);
assert.equal(leaderActivity(brain).tone, "neutral");
assert.equal(
  leaderActivity({ status: "ACTIVE", latest_turn: { status: "RUNNING" } }).tone,
  "running",
);
const html = renderTopology(state, brain, {
  graphLimit: 12,
  graphZoom: 1,
  progressDays: 1,
  sourceHealthy: false,
  sourceAt: "2026-11-12T08:00:00Z",
});
assert.ok(html.includes("graph-viewport stale"));
assert.ok(html.includes('data-topology-target="EGFR"'));
assert.ok(!html.includes("a:old"));
assert.ok(!html.includes("OTHER"));
assert.equal((html.match(/class="graph-edge/g) || []).length, 3);
assert.ok(
  renderTopology(state, brain, {
    graphLimit: 12,
    graphZoom: 1,
    progressDays: 1,
    graphExpanded: true,
  }).includes('aria-label="退出拓扑全屏"'),
);
console.log(
  "Topology projection: activity, ownership, scope, terminal jobs, progress and stale rendering passed",
);

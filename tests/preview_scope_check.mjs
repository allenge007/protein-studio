import assert from "node:assert/strict";
import {
  scopedRows,
  projectScope,
  scopeStats,
  paeRaster,
  changes,
  clone,
  status,
} from "../src/ui/preview/data.js";

const run = (id, candidates, p) => ({
  run: { run_uid: id, run_id: id },
  strategy: p ? { scoring_protocol: p } : {},
  candidates,
});
const rows = scopedRows([
  run(
    "2026-11-12_01",
    [
      {
        candidate_id: "a",
        branch_id: "one",
        contest_score: 0,
        selected: false,
      },
      { candidate_id: "b", branch_id: "two", contest_score: 0.9 },
    ],
    { model: "full", seed: 42 },
  ),
  run(
    "2026-11-11_01",
    [{ candidate_id: "c", branch_id: "one", contest_score: 0.95 }],
    { model: "fast", seed: 42 },
  ),
  run("2026-11-10_01", [{ candidate_id: "old" }]),
]);
assert.equal(rows.length, 4);
assert.equal(
  scopedRows(
    [run("x", [{ branch_id: "one" }, { branch_id: "two" }, {}])],
    "one",
  ).length,
  1,
);
assert.equal(
  scopedRows([run("x", [{ branch_id: "one" }, {}])], "__unknown").length,
  1,
);
assert.deepEqual(
  projectScope(rows, { sort: "score" }).map((x) => x.candidate_id),
  ["a", "b", "c", "old"],
); // No cross-protocol ranking.
assert.deepEqual(
  projectScope(rows, { sort: "score", protocolKey: rows[0]._protocol.key }).map(
    (x) => x.candidate_id,
  ),
  ["b", "a"],
);
assert.equal(scopeStats(projectScope(rows, { query: "2026-11-12" })).total, 2);
assert.equal(scopeStats(rows).t2, 3); // Recorded zero is an evaluated score.
const base = {
  runtime: {
    agent_sessions: 12,
    model_routing: {
      roles: { brain: "strong" },
      tiers: { strong: [{ provider: "local", id: "model" }] },
      gateways: { one: { max_parallel: 2 } },
    },
  },
};
const local = clone(base);
local.runtime.model_routing.roles.brain = "standard";
assert.equal(changes(base, local).length, 1);
assert.equal(base.runtime.model_routing.roles.brain, "strong");
assert.deepEqual(
  paeRaster({
    size: 763,
    stride: 2,
    values: [
      [0, 1],
      [2, 3],
    ],
  }),
  { side: 2, values: [0, 1, 2, 3], originalSize: 763, stride: 2 },
);
assert.equal(status("FAIL")[0], "failed");
assert.equal(status("NOT_EVALUATED")[0], "neutral");
console.log(
  "Preview scope, protocol comparison, zero-score and local edit checks passed.",
);

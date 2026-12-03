// Deterministic completion-budget guard check; no model call and no scientific output.
//
// Usage: node tests/model_context_budget_check.mjs <spec.json> <measurements.json>
// The spec carries a provider payload (or a real prompt text to build one from) and the
// recorded rejection arithmetic. The harness imports the same TypeScript module the
// project Pi extension registers, applies it to that payload, and fails non-zero when the
// recorded overrun is not reproduced or the guarded request is not strictly under the
// window.
import assert from "node:assert/strict";
import { writeFileSync, readFileSync } from "node:fs";
import {
  COMPLETION_GUARD_VERSION, CONTEXT_RESERVE_TOKENS, MAX_BACKGROUND_COMPLETION_TOKENS,
  applyContextGuard, contextInputByteBound, guardedCompletionTokens,
} from "../src/agent_runtime/context_budget.ts";

const [specPath, outPath] = process.argv.slice(2);
if (!specPath || !outPath) {
  console.error("usage: node tests/model_context_budget_check.mjs <spec.json> <out.json>");
  process.exit(2);
}
const spec = JSON.parse(readFileSync(specPath, "utf8"));
const window = spec.context_window;
const recorded = spec.recorded;
const recordedRequests = spec.recorded_requests ?? [recorded];
const payload = spec.payload ?? {
  model: spec.model ?? "recorded-model",
  messages: [{ role: "user", content: spec.prompt_text }],
  max_completion_tokens: spec.requested_completion_tokens ?? recorded.completion_tokens,
};
const field = "max_completion_tokens" in payload ? "max_completion_tokens"
  : "max_tokens" in payload ? "max_tokens" : null;

const measurements = {
  guard_version: COMPLETION_GUARD_VERSION,
  context_window: window,
  reserve_tokens: CONTEXT_RESERVE_TOKENS,
  max_background_completion_tokens: MAX_BACKGROUND_COMPLETION_TOKENS,
  completion_field: field,
  recorded,
  payload_input_byte_bound: contextInputByteBound(payload),
  requested_completion_tokens: field ? payload[field] : null,
};

assert.ok(Number.isInteger(window) && window > 0, "spec must carry a positive context window");
assert.ok(field, "payload must carry max_tokens or max_completion_tokens");
assert.ok(recordedRequests.length > 0, "at least one recorded rejection is required");
measurements.recorded_requests = recordedRequests;
for (const request of recordedRequests) {
  assert.equal(request.input_tokens + request.completion_tokens, request.total_tokens,
    "recorded input + completion must equal the recorded total");
  assert.ok(request.total_tokens > window,
    `recorded request total ${request.total_tokens} must reproduce the overrun over ${window}`);
  assert.ok(request.completion_tokens > window - 65536,
    "recorded completion budget must be a near-window budget, not a normal output cap");
}

const guarded = guardedCompletionTokens(payload, window);
assert.ok(guarded !== null && guarded >= 1, "the guard must produce a positive completion budget");
measurements.guarded_completion_tokens = guarded;
measurements.guarded_totals_using_recorded_inputs = recordedRequests.map(
  request => request.input_tokens + guarded);
measurements.guarded_total_using_byte_bound = contextInputByteBound(payload) + guarded;

assert.ok(guarded <= MAX_BACKGROUND_COMPLETION_TOKENS,
  "guarded completion must respect the background absolute ceiling");
for (const request of recordedRequests) {
  assert.ok(request.input_tokens + guarded < window,
    `recorded input ${request.input_tokens} + guarded completion ${guarded} must stay under ${window}`);
  assert.ok(request.input_tokens + guarded <= window - CONTEXT_RESERVE_TOKENS,
    "the shared reserve must remain free below the window for every recorded input");
}
assert.ok(contextInputByteBound(payload) + guarded < window,
  "byte-bounded input + guarded completion must stay strictly under the window");

// The hook applies only to background sessions; an interactive prompt is untouched.
assert.equal(applyContextGuard(payload, { background: false, contextWindow: window }), undefined,
  "foreground sessions must not be altered");
assert.equal(applyContextGuard(payload, { background: true, contextWindow: 0 }), undefined,
  "an unknown context window must leave the payload untouched");
const guardedPayload = applyContextGuard(payload, { background: true, contextWindow: window });
assert.ok(guardedPayload && typeof guardedPayload === "object", "background payload must be replaced");
assert.equal(guardedPayload[field], guarded, "the guarded payload must carry the bounded budget");
assert.equal(guardedPayload.messages, payload.messages, "message content must be preserved");
assert.equal(guardedPayload.model, payload.model, "model identity must be preserved");
measurements.guarded_payload_completion = guardedPayload[field];
measurements.foreground_unchanged = true;

// Both completion fields are clamped when a provider accepts either name.
const bothFields = { ...payload, max_tokens: payload[field], max_completion_tokens: payload[field] };
const bothGuarded = applyContextGuard(bothFields, { background: true, contextWindow: window });
assert.ok(bothGuarded && bothGuarded.max_tokens <= guarded
  && bothGuarded.max_completion_tokens <= guarded,
  "both completion fields must be bounded when present");
measurements.both_completion_fields_bounded = true;
// A payload already inside the budget is not replaced.
assert.equal(applyContextGuard({ ...payload, [field]: 1024 },
  { background: true, contextWindow: window }), undefined,
  "an already-bounded payload must be left untouched");
measurements.status = "PASSED";
writeFileSync(outPath, JSON.stringify(measurements, null, 1));
console.log(JSON.stringify(measurements, null, 1));

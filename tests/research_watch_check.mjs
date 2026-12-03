// Controlled transport events only; no model calls or scientific output fixtures.
import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { userInfo } from "node:os";
import { watchResearch } from "../src/agent_runtime/research-watch.ts";

const root = process.argv[2];
mkdirSync(join(root, "workspaces/default"), { recursive: true });
writeFileSync(join(root, "workspaces/default/controller.json"), JSON.stringify({ url: "http://controlled.invalid" }));
const timers = new Map();
let nextTimer = 1, signal, requests = 0, widgets = 0, latestWidget;
globalThis.setTimeout = (callback, milliseconds) => {
  const id = nextTimer++; timers.set(id, { callback, milliseconds }); return id;
};
globalThis.clearTimeout = id => timers.delete(id);
const settle = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
const fire = milliseconds => {
  for (const [id, timer] of [...timers]) if (timer.milliseconds === milliseconds) {
    timers.delete(id); timer.callback();
  }
};
globalThis.fetch = async (_url, options) => {
  signal = options.signal;
  const first = requests++ === 0;
  return { ok: true, body: new ReadableStream({ start(controller) {
    if (first) {
      const frames = Array.from({ length: 5000 }, (_, i) => `data: ${JSON.stringify({
        cursor: i + 1, kind: "PI_MESSAGE_UPDATE", actor: "brain", text: `片段${i} `,
      })}\n\n`).join("");
      controller.enqueue(new TextEncoder().encode(frames));
    }
    controller.close();
  } }) };
};
const stop = watchResearch(root, { ui: {
  setStatus() {},
  setWidget(_name, value) { widgets++; latestWidget = value; },
} });
await settle();
assert.equal(requests, 1);
assert.equal(widgets, 1, "a burst should not render once per historical event");
fire(100);
assert.equal(widgets, 2);
assert.match(latestWidget.at(-1), /片段4999/);
for (let i = 0; i < 20; i++) {
  assert.equal(getEventListeners(signal, "abort").length, 1);
  fire(2000);
  await settle();
}
stop();
assert.equal(getEventListeners(signal, "abort").length, 0);
assert.equal(timers.size, 0);
assert.equal(latestWidget, undefined);
const cursorFile = join(root, "workspaces/default/_brain/observers", `${encodeURIComponent(userInfo().username)}.json`);
assert.equal(JSON.parse(readFileSync(cursorFile, "utf8")).cursor, 5000);
console.log("watch replay and cleanup passed");

/** Thin Pi-native extension: Horon tool_call guards, status bar, /research & /dashboard commands. */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { execFile, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";

function projectRoot(cwd: string): string {
  let cur = resolve(cwd);
  while (!existsSync(join(cur, "configs/protocol.yaml"))) {
    const parent = dirname(cur);
    if (parent === cur) return resolve(cwd);
    cur = parent;
  }
  return cur;
}

function pythonBin(root: string): string {
  const venv = join(root, ".venv/bin/python");
  return process.env.PROTEIN_DESIGN_PYTHON || (existsSync(venv) ? venv : "python3");
}

function runCliJson(root: string, args: string[], timeoutMs = 15_000): Promise<any> {
  return new Promise((accept, reject) => {
    execFile(
      pythonBin(root),
      ["-m", "src.cli", "--project", root, ...args],
      { cwd: root, timeout: timeoutMs, maxBuffer: 4 * 1024 * 1024 },
      (err, stdout, stderr) => {
        if (err) return reject(new Error((stderr || err.message || "").trim()));
        try {
          accept(JSON.parse(stdout));
        } catch {
          reject(new Error(`Invalid JSON from src.cli: ${stdout.slice(0, 200)}`));
        }
      },
    );
  });
}

const GUARDED_TOOL_RE = /(?:^|__)(edit|write|edit_file|write_file|bash|submit_batch|open_or_update_arm|rsi_sandbox_eval)$/i;

export default function proteinDesignExtension(pi: ExtensionAPI) {
  let lastStatusSummary = "";

  async function refreshStatusLine(ctx: ExtensionContext) {
    try {
      const root = projectRoot(ctx.cwd);
      const st = await runCliJson(root, ["status"], 8_000);
      const c = st.counts || {};
      const m = st.memory || {};
      const rev = m.pending_reviews ?? 0;
      const ag = m.open_agendas ?? 0;
      const extra = rev > 0 || ag > 0 ? ` | Rev ${rev} · Ag ${ag}` : "";
      lastStatusSummary = `pdesign: ${c.candidates ?? 0} seeds | ${c.active_arms ?? 0} arms | ${c.queued_jobs ?? 0}Q/${c.running_jobs ?? 0}R | Horon ${m.active ?? 0}c/${m.active_guards ?? 0}g${extra}`;
      ctx.ui?.setStatus?.("protein-design", lastStatusSummary);
    } catch {
      // Non-fatal: keep Pi responsive even if DB is not initialized yet
    }
  }

  pi.on("session_start", async (_event, ctx) => {
    await refreshStatusLine(ctx);
  });

  // Inject compact (< 1 KB) live scientific brief + Horon boot guardrails before agent turns
  pi.on("before_agent_start", async (_event, ctx) => {
    await refreshStatusLine(ctx);
  });

  // Horon Redstone Circuit: intercept violating tool calls before execution (< 20 ms)
  pi.on("tool_call", async (event: any, ctx: ExtensionContext) => {
    const toolName = String(event?.toolName || event?.name || "");
    if (!GUARDED_TOOL_RE.test(toolName)) return;
    try {
      const root = projectRoot(ctx.cwd);
      const argsJson = JSON.stringify(event?.input ?? event?.args ?? {});
      await runCliJson(root, ["memory", "sense", "tool_call", argsJson, "--tool", toolName, "--offline"], 3_000).catch(() => {});
      const guard = await runCliJson(root, ["memory", "guard", toolName, argsJson], 3_000);
      if (guard?.decision === "block") {
        const msg = (guard.guards || [])
          .map((g: any) => `[Horon Guard: ${g.name}] ${g.reason}`)
          .join("\n");
        ctx.ui?.notify?.(`Horon intercepted ${toolName}`, "warning");
        return { block: true, reason: msg || `Blocked by Horon guard on ${toolName}` };
      }
      if (guard?.decision === "warn") {
        const msg = (guard.guards || []).map((g: any) => `[Horon Warn: ${g.name}] ${g.reason}`).join(" ");
        ctx.ui?.notify?.(msg, "info");
      }
    } catch {
      // Fail-open only on hook subprocess error so interactive coding is never wedged
    }
  });

  // Feed tool results back to Horon passive sensors
  pi.on("tool_result", async (event: any, ctx: ExtensionContext) => {
    const toolName = String(event?.toolName || event?.name || "");
    if (!GUARDED_TOOL_RE.test(toolName)) return;
    try {
      const root = projectRoot(ctx.cwd);
      const snippet = JSON.stringify(event?.result ?? event?.content ?? "").slice(0, 1200);
      void runCliJson(root, ["memory", "sense", "tool_result", snippet, "--tool", toolName, "--offline"], 3_000).catch(() => {});
    } catch {
      // ignore
    }
  });

  const subActions = ["status", "elites", "rsi", "recall", "memory", "review", "agendas", "wiki", "engines", "tick"];
  pi.registerCommand("research", {
    description: "Inspect flywheel status, MAP-Elites, RSI, Horon+SAG2(JEV) memory, Review Commit queue, or Obsidian SAG2-Wiki",
    getArgumentCompletions: (prefix: string) =>
      subActions.filter((a) => a.startsWith(prefix)).map((value) => ({ value, label: value })),
    handler: async (args: string, ctx: ExtensionContext) => {
      try {
        const root = projectRoot(ctx.cwd);
        const trimmed = args.trim();
        const [action = "status", ...restParts] = trimmed ? trimmed.split(/\s+/) : ["status"];
        const rest = restParts.join(" ");
        let cliArgs: string[];
        if (action === "status") cliArgs = ["status"];
        else if (action === "elites") cliArgs = ["elites", rest || "EGFR"];
        else if (action === "rsi") cliArgs = ["rsi", "online"];
        else if (action === "recall") cliArgs = ["memory", "recall", rest || "TFR1 OOM"];
        else if (action === "memory") cliArgs = ["memory", "status"];
        else if (action === "review") cliArgs = ["review", "list"];
        else if (action === "agendas") cliArgs = ["review", "agendas"];
        else if (action === "engines") cliArgs = ["review", "engines"];
        else if (action === "wiki") cliArgs = rest ? ["wiki", "search", rest] : ["wiki", "tree"];
        else if (action === "tick") cliArgs = ["worker", "--dry-run"];
        else throw new Error(`Use /research ${subActions.join(" | ")}`);

        const res = await runCliJson(root, cliArgs, 20_000);
        pi.sendMessage(
          { customType: "protein-design-status", content: JSON.stringify(res, null, 2), display: true, details: res },
          { triggerTurn: false },
        );
        await refreshStatusLine(ctx);
      } catch (err) {
        ctx.ui?.notify?.(String(err), "error");
      }
    },
  });

  pi.registerCommand("dashboard", {
    description: "Launch or open the lightweight Protein Design Flywheel + Memory dashboard",
    handler: async (args: string, ctx: ExtensionContext) => {
      const root = projectRoot(ctx.cwd);
      const port = Number(args.trim()) || 8765;
      const url = `http://127.0.0.1:${port}/lite`;
      try {
        const probe = await fetch(`http://127.0.0.1:${port}/api/health`, { signal: AbortSignal.timeout(1000) }).catch(() => null);
        if (!probe || !probe.ok) {
          const child = spawn(pythonBin(root), ["-m", "src.cli", "--project", root, "dashboard", "--port", String(port)], {
            cwd: root,
            detached: true,
            stdio: "ignore",
          });
          child.unref();
        }
        const opener = process.platform === "darwin" ? "open" : process.platform === "win32" ? null : "xdg-open";
        if (opener) execFile(opener, [url], () => {});
        ctx.ui?.notify?.(`Dashboard ready at ${url}`, "info");
      } catch (err) {
        ctx.ui?.notify?.(String(err), "error");
      }
    },
  });
}

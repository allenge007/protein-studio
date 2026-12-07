// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StudioApp } from "./main";
import { ToastProvider } from "./ui";
import { WikiView } from "./WikiView";
import { clearApiCacheForTests } from "./api";

beforeEach(() => {
  clearApiCacheForTests();
  window.location.hash = "";
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
  if (typeof window.ResizeObserver === "undefined") {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
      },
    );
  }
  if (typeof window.IntersectionObserver === "undefined") {
    vi.stubGlobal(
      "IntersectionObserver",
      class {
        observe() {}
        unobserve() {}
        disconnect() {}
        takeRecords() {
          return [];
        }
      },
    );
  }
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const MOCK_OVERVIEW = {
  project: "/tmp/protein_design",
  counts: {
    candidates: 131,
    l0_keep: 131,
    predictions: 206,
    active_arms: 12,
    queued_jobs: 8,
    running_jobs: 0,
    succeeded_jobs: 0,
    failed_jobs: 0,
  },
  disk_hold: { active: false },
  storage_mb: 49.5,
  storage_tiers: {
    total_root_mb: 49.5,
    db_mb: 0.3,
    l0_assets_mb: 49.2,
    scratch_mb: 0,
    logs_mb: 0,
    shared_targets_mb: 14.0,
    soft_gb: 10,
    hard_gb: 20,
  },
  targets: [
    {
      target_id: "EGFR",
      molecule_type: "VHH",
      calibrated_vram_gb: 19.0,
      ctrl_ipsae_min: 0.3588,
      best_single: 0.5789,
      best_floor: 0.5733,
      active_arms: 2,
      candidates: 20,
      ctrl_ratio: 1.598,
      with_cif: 14,
      with_pae: 4,
      l0_count: 20,
      len_min: 100,
      len_max: 150,
    },
  ],
  recent_jobs: [],
  memory: {
    total: 9,
    active: 9,
    retired: 0,
    active_guards: 3,
    active_sensors: 2,
    total_hits: 0,
    total_helps: 0,
    total_blocks: 0,
    transition_edges: 12,
  },
  offline_rsi_triggers: { should_trigger: false, reason: "HEALTHY", triggers: [] },
};

const MOCK_MEMORY = {
  db_path: "/tmp/memory.sqlite",
  counts: MOCK_OVERVIEW.memory,
  concepts: [
    {
      id: 4,
      name: "guard_tfr1_oom_offload",
      kind: "guardrail",
      role: "guard",
      target_id: "TFR1",
      when_to_read: "给 TFR1 提交预测前阅读",
      content: "必须启用 esmc_offload + >=21.5G 显存。",
      status: "active",
      is_active: 1,
      hit_count: 1,
      help_count: 0,
      fail_count: 0,
      block_count: 0,
      tags: ["tfr1", "oom"],
      evidence: {},
      suggested_next: [],
      tool_guard: { tool: "submit_batch", args_pattern: "TFR1", action: "block" },
      updated_at: "2026-12-02T00:00:00Z",
    },
  ],
  transitions: [],
  inhibitions: [],
  recent_hook_events: [],
  jev: {
    enabled: true,
    base_url: "http://127.0.0.1:8000/v1",
    model: "typesafe/jev-preview",
    protocol: "auto",
    source: "settings.yaml",
  },
};

describe("Protein Studio vNext (restored authentic style)", () => {
  it("renders Fold-A brand logo, target cards, Horon+SAG2(JEV) recall, and RSI+Cluster view", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        const okJson = (body: unknown) =>
          ({
            ok: true,
            status: 200,
            json: async () => body,
          }) as Response;

        if (url.includes("/api/flywheel/overview")) return okJson(MOCK_OVERVIEW);
        if (url.includes("/api/flywheel/elites")) return okJson({ target_id: "EGFR", elites: [] });
        if (url.includes("/api/memory/overview")) return okJson(MOCK_MEMORY);
        if (url.includes("/api/evolution/reviews")) {
          return okJson({
            reviews: [
              {
                id: 101,
                entity_type: "policy",
                entity_key: "strategy_policy",
                action_kind: "update",
                review_mode: "pre_approval",
                status: "pending",
                title: "切换 TFR1 主力引擎至 BINDCRAFT2_DESIGN",
                rationale: "RFD4 已触及天花板，建议引入梯度幻觉引擎试验",
                before: { gen_eval_slot_ratio: 0.45 },
                after: { gen_eval_slot_ratio: 0.55 },
                evidence: { target_id: "TFR1" },
                wiki_ref: "05_rsi_proposals/prop_tfr1.md",
                created_at: "2026-12-03T08:00:00Z",
              },
            ],
          });
        }
        if (url.includes("/api/evolution/agendas")) {
          return okJson({
            agendas: [
              {
                agenda_id: "ag_1",
                source_concept: "trigger_alt_engine_research",
                target_id: "TFR1",
                agenda_type: "alt_engine_research",
                priority: 85,
                summary: "为 TFR1 调研并试验替代生成引擎",
                payload: {},
                status: "OPEN",
                created_at: "2026-12-03T08:00:00Z",
                updated_at: "2026-12-03T08:00:00Z",
              },
            ],
          });
        }
        if (url.includes("/api/evolution/policy")) {
          return okJson({
            policy: {
              gen_eval_slot_ratio: 0.45,
              explore_share: 0.35,
              ucb_c: 1.0,
              cluster_cap_frac: 0.25,
              noise_band: 0.015,
              stagnant_limit: 2,
              promote_min_ipsae: 0.35,
              engine_weights: {
                BREADTH_DE_NOVO: 1.0,
                PARTIAL_DIFFUSION: 1.0,
                LOCAL_CDR_EVOLVE: 1.0,
                BINDCRAFT2_DESIGN: 0.85,
                PPIFLOW_GEN: 0.75,
                POINT_POLISH: 0.8,
              },
            },
            engines: [
              {
                mode: "PARTIAL_DIFFUSION",
                display_name: "RFD4 Partial Diffusion",
                compute_stage: "gen",
                environment: "protein.rfdiffusion.v1",
                molecule_types: ["VHH", "MINI_BINDER"],
                active_arms: 2,
                total_arms: 3,
                targets_covered: ["EGFR", "TFR1"],
                candidates: 42,
                l0_keep: 18,
                predictions: 30,
                strong_hits: 10,
                avg_ipsae: 0.48,
                max_ipsae: 0.612,
                fail_sig_rate: 0.1,
                gpu_hours: 1.5,
                ctrl_norm_mean: 1.35,
                efficiency_per_gpu_h: 6.67,
                kb_path: "04_models_and_recipes/RFD4_Partial_Diffusion.md",
              },
            ],
          });
        }
        if (url.includes("/api/evolution/archive")) return okJson({ archive: [] });
        if (url.includes("/api/director/status")) {
          return okJson({
            gate: {
              should_wake: true,
              block_reason: null,
              triggers: ["OPEN_AGENDA"],
              trigger_reason: "OPEN_AGENDA",
              enabled: true,
              metrics: {
                total_predictions: 206,
                new_evals_since_watermark: 20,
                min_new_evals: 16,
                open_agendas: 1,
                idle_targets: ["TNFA", "EGFR"],
                free_eligible_gpus: 4,
                min_idle_gpus: 2,
                new_converged_arms: 1,
                runs_24h: 1,
                max_runs_per_day: 8,
                tokens_24h: 2400,
                rolling_tokens_per_eval: 120,
                max_tokens_per_eval: 50000,
                cooldown_minutes: 45,
                cooldown_remaining_min: 0,
              },
            },
            runs: [
              {
                run_id: "dir-test-1",
                status: "SUCCEEDED",
                trigger_reason: "OPEN_AGENDA",
                conclusion: "为 TNFA 开启新探索臂并更新靶点复盘",
                actions: { new_arms: ["TNFA-bc2-v1"], touched_wiki: ["01_targets/TNFA.md"], concepts_delta: 1 },
                tokens_input: 1900,
                tokens_output: 500,
                tokens_total: 2400,
                duration_sec: 42,
                started_at: "2026-12-03T12:00:00Z",
              },
            ],
          });
        }
        if (url.includes("/api/wiki/tree")) {
          return okJson({
            vault_dir: "/tmp/vault",
            sync: { indexed: 1, skipped: 0, removed: 0, total_files: 1 },
            stats: { files: 1, passages: 3, links: 1 },
            notes: [
              {
                path: "01_targets/TFR1.md",
                folder: "01_targets",
                title: "TFR1 靶点档案",
                type: "target",
                targets: ["TFR1"],
                tags: ["tfr1", "dimer"],
                horon_refs: ["guard_tfr1_oom_offload"],
                links_out: ["Multi_Engine_Selection"],
                line_count: 40,
                status: "active",
                updated: "2026-12-03",
              },
            ],
          });
        }
        if (url.includes("/api/wiki/note")) {
          return okJson({
            note: {
              path: "01_targets/TFR1.md",
              abs_path: "/tmp/vault/01_targets/TFR1.md",
              title: "TFR1 靶点档案",
              type: "target",
              frontmatter: {},
              targets: ["TFR1"],
              tags: ["tfr1"],
              horon_refs: ["guard_tfr1_oom_offload"],
              links: [{ target: "Multi_Engine_Selection", label: "Multi_Engine_Selection" }],
              line_count: 40,
              range: [1, 40],
              content:
                "# TFR1 靶点档案\n\n## 失败签名速查\n\n| 签名 | 处置 |\n| :--- | :--- |\n| `NO_CONTACT` | 改用 [[04_models_and_recipes/Multi_Engine_Selection\\|BindCraft2 / PPIFlow]] |\n\n参考 [[Multi_Engine_Selection]]。",
            },
            links: {
              path: "01_targets/TFR1.md",
              outgoing: [{ dst_target: "Multi_Engine_Selection", dst_path: "04_models_and_recipes/Multi_Engine_Selection.md", label: "Multi_Engine_Selection" }],
              backlinks: [{ src_path: "index.md", title: "总目录", label: "TFR1" }],
            },
          });
        }
        if (url.includes("/api/wiki/search")) {
          return okJson({
            query: "TFR1",
            engine: "jev",
            model: "typesafe/jev-preview",
            fallback_reason: null,
            hops: 2,
            expanded_terms: ["esmc_offload"],
            hits: [
              {
                passage_id: 1,
                path: "01_targets/TFR1.md",
                title: "TFR1 靶点档案",
                type: "target",
                heading: "显存与糖基化",
                line_start: 10,
                line_end: 25,
                snippet: "TFR1 二聚体需开启 esmc_offload",
                score: 0.89,
                hop: 1,
                via: "jev_direct",
                targets: ["TFR1"],
                tags: ["tfr1"],
                horon_refs: [],
              },
            ],
          });
        }
        if (url.includes("/api/settings")) {
          return okJson({
            compute_hub_url: "http://127.0.0.1:8771",
            worker_max_concurrent: 4,
            worker_interval_sec: 15,
            jev_enabled: true,
            jev_base_url: "http://127.0.0.1:8000/v1",
            jev_model: "typesafe/jev-preview",
            wiki_vault_dir: "",
            has_env_file: true,
            settings_path: "configs/local/settings.yaml",
          });
        }
        if (url.includes("/api/memory/recall")) {
          return okJson({
            query: "TFR1",
            engine: "jev",
            model: "typesafe/jev-preview",
            fallback_reason: null,
            hops: 1,
            hits: [
              {
                id: 4,
                name: "guard_tfr1_oom_offload",
                kind: "guardrail",
                role: "guard",
                score: 0.81,
                hop: 1,
                when_to_read: "给 TFR1 提交预测前阅读",
                content: "必须启用 offload",
                tags: ["tfr1"],
              },
            ],
          });
        }
        return okJson({
          arms: [],
          candidates: [],
          snapshots: [],
          events: [],
          offline_triggers: { should_trigger: false, reason: "HEALTHY", triggers: [] },
          source: "compute_hub",
          hub_reachable: true,
          gpus: [{ node: "node-94", gpu_index: 0, gpu_name: "A100", status: "FREE", free_vram_gb: 78, total_vram_gb: 80, util_pct: 2, active_leases: 0 }],
          pools: [],
        });
      }),
    );

    render(<StudioApp />);

    await waitFor(() => {
      expect(screen.getByAltText("Protein Studio")).toBeTruthy();
      expect(screen.getByText("自主蛋白质设计工作台")).toBeTruthy();
      expect(screen.getByText("系统实时协作拓扑")).toBeTruthy();
      expect(screen.getAllByText("EGFR").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("Horon 记忆与审阅"));
    await waitFor(() => {
      expect(screen.getByText("Horon 记忆图谱")).toBeTruthy();
      expect(screen.getAllByText(/typesafe\/jev-preview/).length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("SAG2-JEV 召回"));
    await waitFor(() => {
      expect(screen.getByText("引擎: jev")).toBeTruthy();
      expect(screen.getAllByText("guard_tfr1_oom_offload").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByRole("tab", { name: /待审与提交/ }));
    await waitFor(() => {
      expect(screen.getByText("切换 TFR1 主力引擎至 BINDCRAFT2_DESIGN")).toBeTruthy();
      expect(screen.getByTestId("unified-diff-view")).toBeTruthy();
      expect(screen.getByText("+1")).toBeTruthy();
      expect(screen.getByText("-1")).toBeTruthy();
    });

    fireEvent.click(screen.getByText("科研知识库"));
    await waitFor(() => {
      expect(screen.getByText("科研知识库（Obsidian Vault）")).toBeTruthy();
      expect(screen.getAllByText("TFR1 靶点档案").length).toBeGreaterThan(0);
      // Verify real GFM Markdown table + escaped wikilink + Document Outline TOC
      expect(screen.getByRole("table")).toBeTruthy();
      expect(screen.getByText("NO_CONTACT")).toBeTruthy();
      expect(screen.getByText("BindCraft2 / PPIFlow")).toBeTruthy();
      expect(screen.getByText("文档大纲")).toBeTruthy();
      expect(screen.getAllByText("失败签名速查").length).toBeGreaterThanOrEqual(2);
    });

    // Verify collapsible folder tree actually toggles aria-expanded
    const folderBtn = screen.getByRole("button", { name: /01 · 靶点科研档案/ });
    expect(folderBtn.getAttribute("aria-expanded")).toBe("true");
    fireEvent.click(folderBtn);
    expect(folderBtn.getAttribute("aria-expanded")).toBe("false");
    fireEvent.click(folderBtn);
    expect(folderBtn.getAttribute("aria-expanded")).toBe("true");

    fireEvent.click(screen.getByText("RSI 与算力集群"));
    await waitFor(() => {
      expect(screen.getByText("自进化 RSI 与算力集群")).toBeTruthy();
      expect(screen.getByText("为 TNFA 开启新探索臂并更新靶点复盘")).toBeTruthy();
      expect(screen.getByText("RFD4 Partial Diffusion")).toBeTruthy();
      expect(screen.getByText("node-94")).toBeTruthy();
    });

    // Open Settings modal from topbar and verify the 5 non-secret runtime fields
    fireEvent.click(screen.getByLabelText("运行参数设置"));
    await waitFor(() => {
      expect(screen.getByText("运行参数设置")).toBeTruthy();
      expect(screen.getByDisplayValue("http://127.0.0.1:8771")).toBeTruthy();
      expect(screen.getByDisplayValue("typesafe/jev-preview")).toBeTruthy();
    });
    fireEvent.click(screen.getByText("保存配置"));
    await waitFor(() => {
      expect(screen.getByText(/已保存至 configs\/local\/settings\.yaml/)).toBeTruthy();
    });
  });

  it("scales cleanly to 120+ concepts: quadtree collision, auto-cluster, drill-down, compact LOD, and recall subgraph", async () => {
    const { generateSyntheticMemory } = await import("./horon/synthetic");
    const { buildHoronGraph } = await import("./horon/adapter");
    const {
      buildClusterGraph,
      filterGraph,
      resolveRectCollisionsQuadtree,
    } = await import("./horon/graphScale");

    // 1. Quadtree collision stress test on 120 densely packed overlapping cards
    const syn = generateSyntheticMemory(120);
    const graph = buildHoronGraph(syn);
    expect(graph.nodes.length).toBe(120);

    const pts = graph.nodes.map((n, i) => ({
      id: n.id,
      x: (i % 12) * 140,
      y: Math.floor(i / 12) * 32,
    }));
    const t0 = performance.now();
    resolveRectCollisionsQuadtree(pts, () => ({ w: 204, h: 40 }), 14, 10, 120);
    const elapsedMs = performance.now() - t0;
    expect(elapsedMs).toBeLessThan(250);

    // Verify zero pairwise overlaps remain after quadtree relaxation
    let overlaps = 0;
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        if (Math.abs(pts[i].x - pts[j].x) < 204 && Math.abs(pts[i].y - pts[j].y) < 40) {
          overlaps += 1;
        }
      }
    }
    expect(overlaps).toBe(0);

    // 2. Cluster aggregation folds 120 concepts into clean target/domain clusters
    const clustered = buildClusterGraph(graph);
    expect(clustered.clusters.length).toBeGreaterThanOrEqual(7);
    expect(clustered.clusters.length).toBeLessThanOrEqual(14);
    expect(clustered.clusters.reduce((s, c) => s + c.count, 0)).toBe(120);
    expect(clustered.links.length).toBeGreaterThan(0);

    // 3. Recall subgraph isolates top recalled nodes + 1-hop neighbors from 120 concepts
    const recalledGraph = buildHoronGraph(
      syn,
      syn.concepts.slice(0, 4).map((c, idx) => ({
        id: c.id,
        name: c.name,
        kind: c.kind,
        role: c.role,
        target_id: c.target_id,
        score: idx < 2 ? 0.78 - idx * 0.1 : 0.25,
        hop: 1,
        when_to_read: c.when_to_read,
        content: c.content,
        tags: c.tags,
      })),
    );
    const sub = filterGraph(recalledGraph, {
      target: "ALL",
      role: "ALL",
      clusterKey: null,
      recallOnly: true,
    });
    expect(sub.nodes.length).toBeGreaterThanOrEqual(2);
    expect(sub.nodes.length).toBeLessThanOrEqual(16);

    // 4. Mount MemoryView with ?demo_nodes=120 and verify Living Constellation canvas + recall isolation
    window.history.pushState({}, "", "/?demo_nodes=120");
    try {
      const { MemoryView } = await import("./MemoryView");
      render(<MemoryView dark epoch={0} />);

      await waitFor(() => {
        expect(screen.getByText(/星图 · 120 节点/)).toBeTruthy();
        expect(screen.getByText("星座连线")).toBeTruthy();
        expect(screen.getByText("适应画布")).toBeTruthy();
      });

      // Trigger recall on 120 nodes and toggle recall subgraph isolation
      fireEvent.click(screen.getByText("SAG2-JEV 召回"));
      await waitFor(() => {
        expect(screen.getByText("仅看召回子图")).toBeTruthy();
      });
      fireEvent.click(screen.getByText("仅看召回子图"));
      await waitFor(() => {
        expect(screen.getByText("✓ 仅看召回子图")).toBeTruthy();
      });
    } finally {
      window.history.pushState({}, "", "/");
    }
  });

  it("renders Progress Strip, sequence-centric 4-tier workbench with mutation diff & G3, hash window sync, and policy confirmation", async () => {
    clearApiCacheForTests();
    const okJson = (data: unknown) =>
      new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
    window.location.hash = "#/workbench";
    const postSpy = vi.fn();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (init?.method === "POST") {
          postSpy(url, init.headers, init.body);
          return okJson({ applied: true, ok: true });
        }
        if (url.includes("/api/health")) {
          return okJson({ ok: true, vnext: true, workspace_name: "protein_design", csrf_token: "tok-test-123" });
        }
        if (url.includes("/api/flywheel/overview")) {
          return okJson({
            project: "/tmp/protein_design",
            workspace_name: "protein_design",
            counts: {
              candidates: 400,
              unique_sequences: 120,
              l0_keep: 18,
              predictions: 300,
              active_arms: 2,
              queued_jobs: 1,
              running_jobs: 2,
              succeeded_jobs: 50,
              failed_jobs: 0,
            },
            disk_hold: { active: false, disk_used_gb: 1.2, hard_gb: 20 },
            storage_mb: 1200,
            storage_tiers: { total_root_mb: 1200, db_mb: 50, l0_assets_mb: 900, scratch_mb: 0, logs_mb: 10, shared_targets_mb: 20, soft_gb: 10, hard_gb: 20 },
            active_jobs_by_stage: {
              total: { running: 2, queued: 1 },
              by_stage: {
                generation: { running: 1, queued: 0 },
                referee_eval: { running: 1, queued: 1 },
                other: { running: 0, queued: 0 },
              },
              by_target: {},
            },
            targets: [
              {
                target_id: "EGFR",
                molecule_type: "VHH",
                calibrated_vram_gb: 19,
                ctrl_ipsae_min: 0.3588,
                best_single: 0.591,
                best_floor: 0.5795,
                active_arms: 1,
                candidates: 340,
                unique_sequences: 120,
                ctrl_ratio: 1.615,
                with_cif: 12,
                l0_count: 18,
              },
            ],
            recent_jobs: [],
            memory: { total: 22, active: 20, retired: 2, active_guards: 3, active_sensors: 9, total_hits: 90, total_helps: 11, total_blocks: 0, transition_edges: 20 },
            offline_rsi_triggers: { should_trigger: false, reason: "HEALTHY" },
          });
        }
        if (url.includes("/api/flywheel/progress")) {
          return okJson({
            window: url.includes("72h") ? "72h" : "24h",
            generated_at: "2026-12-06T12:00:00Z",
            noise_band: 0.008,
            summary: { window_evals: 73, new_verified_5seed: 5, new_unique_seqs: 12, breakthrough_targets: ["EGFR"], stalled_targets: [] },
            targets: [
              {
                target_id: "EGFR",
                molecule_type: "VHH",
                ctrl_ipsae_min: 0.3588,
                best_floor_now: 0.5795,
                best_floor_at_window_start: 0.5663,
                delta: 0.0132,
                noise_band: 0.008,
                status: "BREAKTHROUGH",
                last_improvement_at: "2026-12-06T10:00:00Z",
                hours_since_improvement: 2.0,
                active_arms: 1,
                window_evals: 73,
                new_verified_5seed: 5,
                new_unique_seqs: 12,
                staircase: [{ ts: "2026-12-06T08:00:00Z", floor: 0.5663, seq_key: "aabbcc1122" }, { ts: "2026-12-06T10:00:00Z", floor: 0.5795, seq_key: "99c986acbd", arm_id: "EGFR-a1", engine_mode: "POINT_POLISH" }],
                window_staircase: [{ ts: "2026-12-06T08:00:00Z", floor: 0.5663, baseline: true }, { ts: "2026-12-06T10:00:00Z", floor: 0.5795, seq_key: "99c986acbd" }],
                scatter_points: [{ ts: "2026-12-06T10:00:00Z", score: 0.5795, n_seeds: 5, is_floor: true, engine_mode: "POINT_POLISH", arm_id: "EGFR-a1", seq_key: "99c986acbd", candidate_id: "EGFR-p60F" }],
                arm_leaderboard: [{ arm_id: "EGFR-a1", engine_mode: "POINT_POLISH", status: "ACTIVE", round_idx: 2, best_floor: 0.5795, best_single: 0.591, delta_floor_window: 0.0132, last_improvement_at: "2026-12-06T10:00:00Z", gpu_hours: 0.5, floor_gain_per_gpu_h: 0.44, window_evals: 20 }],
              },
            ],
          });
        }
        if (url.includes("/api/flywheel/changes")) {
          return okJson({
            window: "24h",
            generated_at: "2026-12-06T12:00:00Z",
            events: [
              { id: "champ:1", occurred_at: "2026-12-06T10:00:00Z", kind: "BREAKTHROUGH", source: "flywheel", target_id: "EGFR", seq_key: "99c986acbd", title: "EGFR 5-seed Floor 刷新 0.5795 (+0.0132)", detail: "序列 99c986acbd" },
            ],
          });
        }
        if (url.includes("/api/flywheel/sequences")) {
          return okJson({
            target_id: "EGFR",
            view: "verified",
            sort: "tiered",
            total_matched: 1,
            counts: { verified: 1, single: 2, unscored: 0, audit: 3, total_unique: 6 },
            sequences: [
              {
                seq_key: "99c986acbd",
                seq_sha256: "99c986acbd0000",
                target_id: "EGFR",
                rep_candidate_id: "EGFR-point-switch-e232-r3-p60F",
                candidate_id: "EGFR-point-switch-e232-r3-p60F",
                arm_id: "EGFR-a1",
                engine_mode: "POINT_POLISH",
                arms: ["EGFR-a1"],
                engine_modes: ["POINT_POLISH"],
                cluster_id: "EGFR-C01",
                family_root: "EGFR-C01",
                parent_cid: "EGFR-seed-01",
                parent_seq_key: "aabbcc1122",
                parent_backbone_id: "EGFR-seed-01",
                mutations: ["Y5F"],
                sequence: "QVQLFESGGGLVQAGGSLRL",
                seq_len: 20,
                alias_count: 3,
                t0_pass_alias_count: 2,
                rejected_alias_count: 1,
                t0_pass: 1,
                rejection_reasons_list: [],
                retention_tier: "L0_KEEP",
                has_cif: true,
                has_pae: true,
                n_seeds: 5,
                n_official_seeds: 5,
                seeds_present: [42, 43, 44, 45, 46],
                eval_tier: "FLOOR_5S",
                is_verified_floor: true,
                seed_conflict: false,
                floor: 0.5795,
                single_best: 0.591,
                ipsae_mean: 0.585,
                g3_status: "PASS",
                first_seen: "2026-12-06T09:00:00Z",
                last_seen: "2026-12-06T10:00:00Z",
              },
            ],
          });
        }
        if (url.includes("/api/flywheel/sequence")) {
          return okJson({
            seq_key: "99c986acbd",
            seq_sha256: "99c986acbd0000",
            eval_tier: "FLOOR_5S",
            is_verified_floor: true,
            n_seeds: 5,
            n_official_seeds: 5,
            floor: 0.5795,
            single_best: 0.591,
            cluster_id: "EGFR-C01",
            mutations: ["Y5F"],
            candidate: {
              candidate_id: "EGFR-point-switch-e232-r3-p60F",
              target_id: "EGFR",
              arm_id: "EGFR-a1",
              parent_cid: "EGFR-seed-01",
              parent_backbone_id: "EGFR-seed-01",
              cluster_id: "EGFR-C01",
              sequence: "QVQLFESGGGLVQAGGSLRL",
              seq_len: 20,
              generation_round: 3,
              t0_pass: 1,
              rejection_reasons_list: [],
              retention_tier: "L0_KEEP",
              has_cif: true,
              has_pae: true,
              n_seeds: 5,
              created_at: "2026-12-06T09:00:00Z",
            },
            predictions: [
              { prediction_id: "p42", seed: 42, tier: "T2", ipsae_min: 0.5795, ipsae_t_to_b: 0.72, ipsae_b_to_t: 0.5795, assembly_status: "PASS", g3_status: "PASS", glycan_min_dist_a: 6.4, independent_delta: 0.0, created_at: "2026-12-06T10:00:00Z" },
            ],
            aliases: [
              { candidate_id: "EGFR-point-switch-e232-r3-p60F", arm_id: "EGFR-a1", engine_mode: "POINT_POLISH", generation_round: 3, t0_pass: true, rejection_reasons_list: [], retention_tier: "L0_KEEP", has_cif: true, has_pae: true, created_at: "2026-12-06T09:00:00Z" },
            ],
            parent: { candidate_id: "EGFR-seed-01", seq_key: "aabbcc1122", arm_id: "EGFR-a1", n_seeds: 5, floor: 0.5663, single_best: 0.58 },
            children: [],
          });
        }
        if (url.includes("/api/evolution/policy")) {
          return okJson({
            policy: { gen_eval_slot_ratio: 0.4, explore_share: 0.25, ucb_c: 1.4, cluster_cap_frac: 0.35, noise_band: 0.008, stagnant_limit: 2, promote_min_ipsae: 0.55, engine_weights: {} },
            engines: [{ mode: "PARTIAL_DIFFUSION", display_name: "RFD4 Partial Diffusion", compute_stage: "gen", environment: "env_rfd4", molecule_types: ["VHH"], active_arms: 1, total_arms: 2, targets_covered: ["EGFR"], candidates: 100, unique_sequences: 80, scored_sequences: 60, strong_sequences: 24, strong_hits: 24, strong_hit_rate: 0.4, l0_keep: 10, predictions: 150, avg_ipsae: 0.52, max_ipsae: 0.61, fail_sig_rate: 0.1, gpu_hours: 1.5, ctrl_norm_mean: 1.4, efficiency_per_gpu_h: 0.9, kb_path: "" }],
          });
        }
        return okJson({
          arms: [],
          elites: [],
          snapshots: [
            { snap_id: 2, window_start: "2026-12-06T08:00:00Z", window_end: "2026-12-06T10:00:00Z", gpu_useful_ratio: 0.95, queue_starve_sec: 0, tokens_total: 1000, valid_eval_count: 25, tokens_per_eval: 40, disk_used_gb: 1.2, db_write_p99_ms: 0 },
            { snap_id: 1, window_start: "2026-12-06T06:00:00Z", window_end: "2026-12-06T08:00:00Z", gpu_useful_ratio: 0.9, queue_starve_sec: 0, tokens_total: 800, valid_eval_count: 15, tokens_per_eval: 53, disk_used_gb: 1.1, db_write_p99_ms: 0 },
          ],
          events: [],
          offline_triggers: { should_trigger: false, reason: "HEALTHY" },
          source: "compute_hub",
          hub_reachable: true,
          gpus: [],
          pools: [],
          reviews: [],
          agendas: [],
          archive: [],
          gate: { should_wake: false, enabled: true, triggers: [], trigger_reason: "OK", metrics: { total_predictions: 300, new_evals_since_watermark: 5, min_new_evals: 12, open_agendas: 0, idle_targets: [], free_eligible_gpus: 2, min_idle_gpus: 2, new_converged_arms: 0, runs_24h: 2, max_runs_per_day: 48, tokens_24h: 10000, rolling_tokens_per_eval: 100, max_tokens_per_eval: 50000, cooldown_minutes: 0, cooldown_remaining_min: 0 } },
          runs: [],
        });
      }),
    );

    const { container } = render(<StudioApp />);

    // 1. Overview shows 7-Track Progress Strip & Recent Changes Feed
    await waitFor(() => {
      expect(screen.getByText(/七赛道进展条/)).toBeTruthy();
      expect(screen.getByText(/最近关键变化时间线/)).toBeTruthy();
      expect(screen.getByText(/EGFR 5-seed Floor 刷新/)).toBeTruthy();
    });

    // 2. Global window switch updates URL hash
    fireEvent.click(screen.getByRole("tab", { name: "72h" }));
    await waitFor(() => {
      expect(window.location.hash).toContain("w=72h");
    });

    // 3. Target workbench shows 4-tier tabs, alias badge, G3 PASS, and .fw-mut highlight
    fireEvent.click(screen.getByText("研究靶点"));
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: /已验证 Floor \(1\)/ })).toBeTruthy();
      expect(screen.getByRole("tab", { name: /拦截审计 \(3\)/ })).toBeTruthy();
      expect(screen.getByText(/G3 ✓ 6\.4Å/)).toBeTruthy();
      expect(container.querySelector("mark.fw-mut")?.textContent).toBe("F");
    });

    // 4. Policy shift opens ConfirmModal before POSTing
    fireEvent.click(screen.getByText("RSI 与算力集群"));
    await waitFor(() => {
      expect(screen.getByText("偏重生成 (+10%)")).toBeTruthy();
      expect(screen.getByText(/40% \(24\/60\)/)).toBeTruthy();
    });
    fireEvent.click(screen.getByText("偏重生成 (+10%)"));
    expect(postSpy).not.toHaveBeenCalled();
    await waitFor(() => {
      expect(screen.getByText("确认调整 Gen:Eval 算力槽位配比")).toBeTruthy();
    });
    fireEvent.click(screen.getByText("确认更新策略"));
    await waitFor(() => {
      expect(postSpy).toHaveBeenCalledTimes(1);
    });
  });

  it("keeps global stale banner and shows inline cluster warning when /api/flywheel/cluster fails after unrelated success", async () => {
    let failCluster = false;
    let triggerErr = false;
    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/flywheel/overview")) return okJson(MOCK_OVERVIEW);
        if (url.includes("/api/flywheel/cluster")) {
          if (failCluster) {
            return { ok: false, status: 503, text: async () => "cluster timeout" } as unknown as Response;
          }
          return okJson({
            source: "compute_hub",
            hub_reachable: true,
            gpus: [
              {
                provider_id: "rtai",
                node: "rtai-node-94",
                host: "rtai-node-94",
                gpu_index: 0,
                gpu_uuid: "GPU-94",
                gpu_name: "NVIDIA A10",
                status: "FREE",
                free_vram_gb: 22.0,
                total_vram_gb: 24.0,
                util_pct: 0.0,
                active_leases: 0,
              },
            ],
            pools: [{ provider_id: "rtai" }],
          });
        }
        if (url.includes("/api/director/status")) {
          if (triggerErr) {
            return { ok: false, status: 500, text: async () => "director err" } as unknown as Response;
          }
          return okJson({ gate: null, runs: [] });
        }
        if (url.includes("/api/evolution/policy")) {
          return okJson({
            policy: { gen_eval_slot_ratio: 0.4, explore_share: 0.25, ucb_c: 1.4, cluster_cap_frac: 0.35, noise_band: 0.008, stagnant_limit: 2, promote_min_ipsae: 0.55, engine_weights: {} },
            engines: [],
          });
        }
        return okJson({ snapshots: [], events: [], offline_triggers: { should_trigger: false }, agendas: [], archive: [], runs: [] });
      }),
    );

    render(<StudioApp />);
    fireEvent.click(screen.getAllByText("RSI 与算力集群")[0]);
    await waitFor(() => {
      expect(screen.getByText("rtai-node-94")).toBeTruthy();
      expect(screen.getAllByText(/FREE/).length).toBeGreaterThan(0);
    });

    // Next refresh: cluster fails with 503 while unrelated endpoints (overview, director, policy) succeed
    failCluster = true;
    fireEvent.click(screen.getByLabelText("刷新状态 (R)"));
    await waitFor(() => {
      expect(screen.getByText("数据可能过期 (STALE)")).toBeTruthy();
      expect(screen.getByText("缓存可能过期 (STALE)")).toBeTruthy();
      expect(screen.getByText(/算力集群刷新失败，当前展示为缓存快照/)).toBeTruthy();
    });
  });

  it("flags compute_hub_cached snapshot with hub_reachable=true as stale and restores global banner after navigation", async () => {
    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/flywheel/overview")) return okJson(MOCK_OVERVIEW);
        if (url.includes("/api/flywheel/cluster")) {
          return okJson({
            source: "compute_hub_cached",
            hub_reachable: true,
            stale: true,
            hub_error: "live gpu probe timed out",
            gpus: [
              {
                provider_id: "rtai",
                node: "rtai-node-94",
                host: "rtai-node-94",
                gpu_index: 0,
                gpu_uuid: "GPU-94",
                gpu_name: "NVIDIA A10",
                status: "FREE",
                free_vram_gb: 22.0,
                total_vram_gb: 24.0,
                util_pct: 0.0,
                active_leases: 0,
              },
            ],
            pools: [{ provider_id: "rtai" }],
          });
        }
        if (url.includes("/api/director/status")) return okJson({ gate: null, runs: [] });
        if (url.includes("/api/evolution/policy")) {
          return okJson({
            policy: { gen_eval_slot_ratio: 0.4, explore_share: 0.25, ucb_c: 1.4, cluster_cap_frac: 0.35, noise_band: 0.008, stagnant_limit: 2, promote_min_ipsae: 0.55, engine_weights: {} },
            engines: [],
          });
        }
        return okJson({ snapshots: [], events: [], offline_triggers: { should_trigger: false }, agendas: [], archive: [], runs: [] });
      }),
    );

    render(<StudioApp />);
    fireEvent.click(screen.getAllByText("RSI 与算力集群")[0]);
    await waitFor(() => {
      expect(screen.getByText("数据可能过期 (STALE)")).toBeTruthy();
      expect(screen.getByText("缓存可能过期 (STALE)")).toBeTruthy();
      expect(screen.getAllByText(/live gpu probe timed out/).length).toBeGreaterThanOrEqual(2);
    });

    // Navigate away -> stale resource unmounts and topbar STALE badge clears
    fireEvent.click(screen.getAllByText("研究靶点")[0]);
    await waitFor(() => {
      expect(screen.queryByText("缓存可能过期 (STALE)")).toBeNull();
      expect(screen.queryByText("数据可能过期 (STALE)")).toBeNull();
    });

    // Navigate back -> cached stale resource re-subscribes without refetching and restores global STALE banner
    fireEvent.click(screen.getAllByText("RSI 与算力集群")[0]);
    await waitFor(() => {
      expect(screen.getByText("数据可能过期 (STALE)")).toBeTruthy();
      expect(screen.getByText("缓存可能过期 (STALE)")).toBeTruthy();
    });
  });

  it("flags retained FREE cluster GPUs as stale when pools report non-disabled probe_error", async () => {
    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/flywheel/overview")) return okJson(MOCK_OVERVIEW);
        if (url.includes("/api/flywheel/cluster")) {
          return okJson({
            source: "compute_hub",
            hub_reachable: true,
            stale: false,
            hub_error: null,
            gpus: [
              {
                provider_id: "rtai",
                node: "rtai-node-94",
                host: "rtai-node-94",
                gpu_index: 0,
                gpu_uuid: "GPU-94",
                gpu_name: "NVIDIA A10",
                status: "FREE",
                free_vram_gb: 22.0,
                total_vram_gb: 24.0,
                util_pct: 0.0,
                active_leases: 0,
              },
            ],
            pools: [{ provider_id: "rtai", mode: "auto", probe_error: "ssh timeout on rtai-node-94" }],
          });
        }
        if (url.includes("/api/director/status")) return okJson({ gate: null, runs: [] });
        if (url.includes("/api/evolution/policy")) {
          return okJson({
            policy: { gen_eval_slot_ratio: 0.4, explore_share: 0.25, ucb_c: 1.4, cluster_cap_frac: 0.35, noise_band: 0.008, stagnant_limit: 2, promote_min_ipsae: 0.55, engine_weights: {} },
            engines: [],
          });
        }
        return okJson({ snapshots: [], events: [], offline_triggers: { should_trigger: false }, agendas: [], archive: [], runs: [] });
      }),
    );

    render(<StudioApp />);
    fireEvent.click(screen.getAllByText("RSI 与算力集群")[0]);
    await waitFor(() => {
      expect(screen.getByText("数据可能过期 (STALE)")).toBeTruthy();
      expect(screen.getByText("缓存可能过期 (STALE)")).toBeTruthy();
      expect(screen.getAllByText(/rtai: ssh timeout on rtai-node-94/).length).toBeGreaterThanOrEqual(2);
    });
  });

  it("revalidates cached Wiki note when reopening after external edit", async () => {
    let alphaContent = "# Alpha Note\n\nAlpha body v1";
    let alphaGetCount = 0;

    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/wiki/tree")) {
          return okJson({
            vault_dir: "/tmp/vault",
            sync: { indexed: 2, skipped: 0, removed: 0, total_files: 2 },
            stats: { files: 2, passages: 2, links: 0 },
            notes: [
              { path: "alpha.md", folder: "", title: "Alpha Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 3, status: "active", updated: "2026-12-07" },
              { path: "beta.md", folder: "", title: "Beta Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 3, status: "active", updated: "2026-12-07" },
            ],
          });
        }
        if (url.includes("/api/wiki/note") && url.includes("alpha.md")) {
          alphaGetCount += 1;
          return okJson({
            note: { path: "alpha.md", abs_path: "/tmp/vault/alpha.md", title: "Alpha Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 3, range: [1, 3], content: alphaContent },
            links: { path: "alpha.md", outgoing: [], backlinks: [] },
          });
        }
        if (url.includes("/api/wiki/note") && url.includes("beta.md")) {
          return okJson({
            note: { path: "beta.md", abs_path: "/tmp/vault/beta.md", title: "Beta Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 3, range: [1, 3], content: "# Beta Note\n\nBeta body only" },
            links: { path: "beta.md", outgoing: [], backlinks: [] },
          });
        }
        return okJson({});
      }),
    );

    render(
      <ToastProvider>
        <WikiView epoch={0} initialPath="alpha.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Alpha body v1")).toBeTruthy();
    });
    expect(alphaGetCount).toBe(1);

    // Switch to Note B
    fireEvent.click(screen.getByRole("button", { name: /Beta Note/ }));
    await waitFor(() => {
      expect(screen.getByText("Beta body only")).toBeTruthy();
    });

    // External edit mutates Note A while viewing Note B (with unchanged epoch=0)
    alphaContent = "# Alpha Note\n\nAlpha body v2 external edit";

    // Reopen Note A -> must issue a fresh GET and render updated body
    fireEvent.click(screen.getByRole("button", { name: /Alpha Note/ }));
    await waitFor(() => {
      expect(screen.getByText("Alpha body v2 external edit")).toBeTruthy();
    });
    expect(alphaGetCount).toBe(2);
  });

  it("issues follow-up GET and drops stale response when epoch invalidates an in-flight GET", async () => {
    let alphaGetCount = 0;
    const firstGetResolver: { fn: ((res: Response) => void) | null } = { fn: null };

    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/wiki/tree")) {
          return Promise.resolve(
            okJson({
              vault_dir: "/tmp/vault",
              sync: { indexed: 1, skipped: 0, removed: 0, total_files: 1 },
              stats: { files: 1, passages: 1, links: 0 },
              notes: [
                { path: "alpha.md", folder: "", title: "Alpha Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 3, status: "active", updated: "2026-12-07" },
              ],
            }),
          );
        }
        if (url.includes("/api/wiki/note") && url.includes("alpha.md")) {
          alphaGetCount += 1;
          if (alphaGetCount === 1) {
            return new Promise<Response>((resolve) => {
              firstGetResolver.fn = resolve;
            });
          }
          return Promise.resolve(
            okJson({
              note: { path: "alpha.md", abs_path: "/tmp/vault/alpha.md", title: "Alpha Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 3, range: [1, 3], content: "# Alpha Note\n\nAlpha fresh post-write body" },
              links: { path: "alpha.md", outgoing: [], backlinks: [] },
            }),
          );
        }
        return Promise.resolve(okJson({}));
      }),
    );

    const { rerender } = render(
      <ToastProvider>
        <WikiView epoch={0} initialPath="alpha.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    await waitFor(() => {
      expect(alphaGetCount).toBe(1);
    });

    // Write completes and bumps epoch while GET #1 is still in flight
    rerender(
      <ToastProvider>
        <WikiView epoch={1} initialPath="alpha.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    // Resolve GET #1 with stale pre-write content -> must trigger GET #2 and ignore stale body
    firstGetResolver.fn?.(
      okJson({
        note: { path: "alpha.md", abs_path: "/tmp/vault/alpha.md", title: "Alpha Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 3, range: [1, 3], content: "# Alpha Note\n\nAlpha stale pre-write body" },
        links: { path: "alpha.md", outgoing: [], backlinks: [] },
      }),
    );

    await waitFor(() => {
      expect(screen.getByText("Alpha fresh post-write body")).toBeTruthy();
    });
    expect(alphaGetCount).toBe(2);
    expect(screen.queryByText("Alpha stale pre-write body")).toBeNull();
  });

  it("shows retryable conflict error and Retry action instead of 'not found' when HTTP 409 occurs on first open", async () => {
    let attempts = 0;

    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/wiki/tree")) {
          return Promise.resolve(
            okJson({
              vault_dir: "/tmp/vault",
              sync: { indexed: 1, skipped: 0, removed: 0, total_files: 1 },
              stats: { files: 1, passages: 1, links: 0 },
              notes: [
                { path: "conflict.md", folder: "", title: "Conflict Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 2, status: "active", updated: "2026-12-07" },
              ],
            }),
          );
        }
        if (url.includes("/api/wiki/note") && url.includes("conflict.md")) {
          attempts += 1;
          if (attempts === 1) {
            return Promise.resolve({
              ok: false,
              status: 409,
              json: async () => ({
                error: "Vault note changed concurrently while indexing; please retry",
                path: "conflict.md",
                retryable: true,
              }),
            } as Response);
          }
          return Promise.resolve(
            okJson({
              note: { path: "conflict.md", abs_path: "/tmp/vault/conflict.md", title: "Conflict Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 2, range: [1, 2], content: "# Conflict Note\n\nConverged body after retry" },
              links: { path: "conflict.md", outgoing: [], backlinks: [] },
            }),
          );
        }
        return Promise.resolve(okJson({}));
      }),
    );

    render(
      <ToastProvider>
        <WikiView epoch={0} initialPath="conflict.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("笔记正在同步更新，请点击重试")).toBeTruthy();
    });
    expect(screen.queryByText("未找到该笔记")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "重试加载" }));
    await waitFor(() => {
      expect(screen.getByText("Converged body after retry")).toBeTruthy();
    });
    expect(attempts).toBe(2);
  });

  it("shows conflict banner on cached note revalidation 409 and never offers retry on 404 without 'not found'", async () => {
    let conflictGetCount = 0;

    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/wiki/tree")) {
          return Promise.resolve(
            okJson({
              vault_dir: "/tmp/vault",
              sync: { indexed: 2, skipped: 0, removed: 0, total_files: 2 },
              stats: { files: 2, passages: 2, links: 0 },
              notes: [
                { path: "cached.md", folder: "", title: "Cached Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 2, status: "active", updated: "2026-12-07" },
                { path: "gone.md", folder: "", title: "Gone Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 1, status: "active", updated: "2026-12-07" },
              ],
            }),
          );
        }
        if (url.includes("/api/wiki/note") && url.includes("cached.md")) {
          conflictGetCount += 1;
          if (conflictGetCount === 1) {
            return Promise.resolve(
              okJson({
                note: { path: "cached.md", abs_path: "/tmp/vault/cached.md", title: "Cached Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 2, range: [1, 2], content: "# Cached Note\n\nCached body v1" },
                links: { path: "cached.md", outgoing: [], backlinks: [] },
              }),
            );
          }
          if (conflictGetCount === 2) {
            return Promise.resolve({
              ok: false,
              status: 409,
              json: async () => ({
                error: "Vault note changed concurrently while indexing; please retry",
                path: "cached.md",
                retryable: true,
              }),
            } as Response);
          }
          return Promise.resolve(
            okJson({
              note: { path: "cached.md", abs_path: "/tmp/vault/cached.md", title: "Cached Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 2, range: [1, 2], content: "# Cached Note\n\nUpdated body v2" },
              links: { path: "cached.md", outgoing: [], backlinks: [] },
            }),
          );
        }
        if (url.includes("/api/wiki/note") && url.includes("gone.md")) {
          return Promise.resolve({
            ok: false,
            status: 404,
            json: async () => ({ error: "Invalid path" }),
          } as Response);
        }
        return Promise.resolve(okJson({}));
      }),
    );

    render(
      <ToastProvider>
        <WikiView epoch={0} initialPath="cached.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Cached body v1")).toBeTruthy();
    });

    // Switch to gone.md which returns HTTP 404 with message "Invalid path" (no "not found") -> MUST show 未找到该笔记 with NO retry button
    fireEvent.click(screen.getByRole("button", { name: /Gone Note/ }));
    await waitFor(() => {
      expect(screen.getByText("未找到该笔记")).toBeTruthy();
    });
    expect(screen.queryByRole("button", { name: "重试加载" })).toBeNull();

    // Switch back to cached.md -> revalidation hits HTTP 409 while cached body stays visible AND inline conflict banner appears
    fireEvent.click(screen.getByRole("button", { name: /Cached Note/ }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeTruthy();
    });
    expect(screen.getByText("Cached body v1")).toBeTruthy();
    expect(screen.getByText(/HTTP 409/)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "重试加载" }));
    await waitFor(() => {
      expect(screen.getByText("Updated body v2")).toBeTruthy();
    });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("evicts stale cached body and offers no retry when revalidation returns HTTP 404 without 'not found'", async () => {
    let otherGetCount = 0;
    let mainGetCount = 0;

    const okJson = (body: unknown) =>
      ({
        ok: true,
        status: 200,
        json: async () => body,
      }) as Response;

    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes("/api/wiki/tree")) {
          return Promise.resolve(
            okJson({
              vault_dir: "/tmp/vault",
              sync: { indexed: 2, skipped: 0, removed: 0, total_files: 2 },
              stats: { files: 2, passages: 2, links: 0 },
              notes: [
                { path: "main404.md", folder: "", title: "Main Cached", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 2, status: "active", updated: "2026-12-07" },
                { path: "other404.md", folder: "", title: "Other Note", type: "note", targets: [], tags: [], horon_refs: [], links_out: [], line_count: 2, status: "active", updated: "2026-12-07" },
              ],
            }),
          );
        }
        if (url.includes("/api/wiki/note") && url.includes("main404.md")) {
          mainGetCount += 1;
          if (mainGetCount === 1) {
            return Promise.resolve(
              okJson({
                note: { path: "main404.md", abs_path: "/tmp/vault/main404.md", title: "Main Cached", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 2, range: [1, 2], content: "# Main Cached\n\nStale cached body 404" },
                links: { path: "main404.md", outgoing: [], backlinks: [] },
              }),
            );
          }
          return Promise.resolve({
            ok: false,
            status: 404,
            json: async () => ({ error: "Invalid path" }),
          } as Response);
        }
        if (url.includes("/api/wiki/note") && url.includes("other404.md")) {
          otherGetCount += 1;
          return Promise.resolve(
            okJson({
              note: { path: "other404.md", abs_path: "/tmp/vault/other404.md", title: "Other Note", type: "note", frontmatter: {}, targets: [], tags: [], horon_refs: [], links: [], line_count: 2, range: [1, 2], content: `# Other Note\n\nOther body ${otherGetCount}` },
              links: { path: "other404.md", outgoing: [], backlinks: [] },
            }),
          );
        }
        return Promise.resolve(okJson({}));
      }),
    );

    render(
      <ToastProvider>
        <WikiView epoch={0} initialPath="main404.md" onOpenMemory={() => {}} />
      </ToastProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText("Stale cached body 404")).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: /Other Note/ }));
    await waitFor(() => {
      expect(screen.getByText("Other body 1")).toBeTruthy();
    });

    // Switch back to previously cached main404.md whose revalidation now returns 404 "Invalid path"
    fireEvent.click(screen.getByRole("button", { name: /Main Cached/ }));
    await waitFor(() => {
      expect(screen.getByText("未找到该笔记")).toBeTruthy();
    });
    expect(screen.queryByText("Stale cached body 404")).toBeNull();
    expect(screen.queryByRole("button", { name: "重试加载" })).toBeNull();
  });
});

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { StudioApp } from "./main";

beforeEach(() => {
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
});

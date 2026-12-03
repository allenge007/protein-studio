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
        if (url.includes("/api/settings")) {
          return okJson({
            compute_hub_url: "http://127.0.0.1:8771",
            worker_max_concurrent: 4,
            worker_interval_sec: 15,
            jev_enabled: true,
            jev_base_url: "http://127.0.0.1:8000/v1",
            jev_model: "typesafe/jev-preview",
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

    fireEvent.click(screen.getByText("Horon 记忆与召回"));
    await waitFor(() => {
      expect(screen.getByText("Horon 记忆图谱")).toBeTruthy();
      expect(screen.getAllByText(/typesafe\/jev-preview/).length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("SAG2-JEV 召回"));
    await waitFor(() => {
      expect(screen.getByText("引擎: jev")).toBeTruthy();
      expect(screen.getAllByText("guard_tfr1_oom_offload").length).toBeGreaterThan(0);
    });

    fireEvent.click(screen.getByText("RSI 与算力集群"));
    await waitFor(() => {
      expect(screen.getByText("自进化 RSI 与算力集群")).toBeTruthy();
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

    // 4. Mount MemoryView with ?demo_nodes=120 and verify auto-clustering & drill-down
    window.history.pushState({}, "", "/?demo_nodes=120");
    try {
      const { MemoryView } = await import("./MemoryView");
      render(<MemoryView dark epoch={0} />);

      await waitFor(() => {
        expect(screen.getByText(/簇聚合 ·/)).toBeTruthy();
        expect(screen.getByText(/个主题簇/)).toBeTruthy();
      });

      // Click a target cluster card to drill into it
      const tfr1Card = screen
        .getAllByText("靶点 TFR1")
        .find((el) => el.classList.contains("hg-cluster-title"));
      expect(tfr1Card).toBeTruthy();
      fireEvent.mouseDown(tfr1Card!);
      fireEvent.mouseUp(window);
      await waitFor(() => {
        expect(screen.getByText(/全部主题簇 \/ 靶点 TFR1/)).toBeTruthy();
      });

      // Switch to Flat view -> enters Compact Pill LOD for 120 nodes
      fireEvent.click(screen.getByText("平铺"));
      await waitFor(() => {
        expect(screen.getByText(/紧凑胶囊 · 120 卡/)).toBeTruthy();
      });

      // Trigger recall on 120 nodes -> auto-isolates recall subgraph
      fireEvent.click(screen.getByText("SAG2-JEV 召回"));
      await waitFor(() => {
        expect(screen.getByText("✓ 仅看召回子图")).toBeTruthy();
      });
    } finally {
      window.history.pushState({}, "", "/");
    }
  });
});

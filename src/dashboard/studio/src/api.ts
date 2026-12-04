import { useCallback, useEffect, useState } from "react";
import type { Obj } from "./domain";

export interface TargetSummary {
  target_id: string;
  molecule_type: string;
  calibrated_vram_gb?: number | null;
  ctrl_ipsae_min?: number | null;
  best_single?: number | null;
  best_floor?: number | null;
  active_arms: number;
  candidates: number;
  ctrl_ratio?: number | null;
  with_cif?: number;
  with_pae?: number;
  l0_count?: number;
  len_min?: number;
  len_max?: number;
}

export interface StorageTiers {
  total_root_mb: number;
  db_mb: number;
  l0_assets_mb: number;
  scratch_mb: number;
  logs_mb: number;
  shared_targets_mb: number;
  soft_gb: number;
  hard_gb: number;
}

export interface GpuJobRow {
  job_id: string;
  arm_id: string;
  target_id: string;
  kind: string;
  environment?: string;
  host?: string | null;
  gpu_index?: number | null;
  requested_vram_gb: number;
  observed_peak_mb?: number | null;
  n_preds_planned: number;
  n_preds_done: number;
  status: string;
  error_summary?: string | null;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface FlywheelOverview {
  project: string;
  counts: {
    candidates: number;
    l0_keep: number;
    predictions: number;
    active_arms: number;
    queued_jobs: number;
    running_jobs: number;
    succeeded_jobs: number;
    failed_jobs: number;
  };
  disk_hold: { active: boolean; disk_used_gb?: number; hard_gb?: number };
  storage_mb: number;
  storage_tiers: StorageTiers;
  targets: TargetSummary[];
  recent_jobs: GpuJobRow[];
  memory: MemoryCounts;
  offline_rsi_triggers: {
    should_trigger: boolean;
    reason?: string;
    triggers?: string[];
  };
}

export interface FlywheelArm {
  arm_id: string;
  target_id: string;
  parent_arm_id?: string | null;
  epitope_id: string;
  engine_mode: string;
  recipe_json: string;
  recipe?: Obj;
  status: string;
  round_idx: number;
  best_floor_score?: number | null;
  best_single_score?: number | null;
  stagnant_rounds: number;
  gpu_hours_spent: number;
  priority_ucb: number;
  updated_at: string;
}

export interface EliteRow {
  cluster_id: string;
  candidate_id: string;
  arm_id: string;
  engine_mode?: string;
  seq_len: number;
  n_seeds: number;
  ipsae_worst?: number | null;
  ipsae_mean?: number | null;
  ipsae_best?: number | null;
  plddt_mean?: number | null;
  ctrl_ratio?: number | null;
  has_cif: boolean;
  has_pae: boolean;
  cif_relpath?: string | null;
  pae_u8_relpath?: string | null;
  cluster_members: number;
}

export interface CandidateRow {
  candidate_id: string;
  target_id: string;
  arm_id: string;
  parent_cid?: string | null;
  parent_backbone_id: string;
  cluster_id?: string | null;
  sequence: string;
  seq_len: number;
  generation_round: number;
  t0_pass: number;
  rejection_reasons_list: string[];
  diagnostic_sig?: string | null;
  retention_tier: string;
  cif_relpath?: string | null;
  pae_u8_relpath?: string | null;
  has_cif: boolean;
  has_pae: boolean;
  n_seeds: number;
  ipsae_worst?: number | null;
  ipsae_mean?: number | null;
  ipsae_best?: number | null;
  plddt_mean?: number | null;
  max_peak_vram_mb?: number | null;
  avg_inference_sec?: number | null;
  created_at: string;
}

export interface PredictionRow {
  prediction_id: string;
  seed: number;
  tier: string;
  ipsae_min?: number | null;
  ipsae_t_to_b?: number | null;
  ipsae_b_to_t?: number | null;
  ipsae_max?: number | null;
  plddt_binder?: number | null;
  plddt_complex?: number | null;
  assembly_status?: string | null;
  glycan_min_dist_a?: number | null;
  clash_pairs?: number | null;
  independent_delta?: number | null;
  peak_vram_mb?: number | null;
  inference_sec?: number | null;
  created_at: string;
}

export interface CandidateDetail {
  candidate: CandidateRow & { cdr1?: string; cdr2?: string; cdr3?: string };
  target?: Obj | null;
  predictions: PredictionRow[];
  children: { candidate_id: string; arm_id: string; generation_round: number; retention_tier: string }[];
}

export interface MemoryCounts {
  total: number;
  active: number;
  retired: number;
  active_guards: number;
  active_sensors: number;
  active_triggers?: number;
  pending_reviews?: number;
  open_agendas?: number;
  total_hits: number;
  total_helps: number;
  total_blocks: number;
  transition_edges: number;
}

export interface MemoryConcept {
  id: number;
  name: string;
  kind: string;
  role: string;
  target_id?: string | null;
  when_to_read: string;
  content: string;
  kb_path?: string;
  pending_approval?: number;
  status: string;
  is_active: number;
  hit_count: number;
  help_count: number;
  fail_count: number;
  block_count: number;
  tags: string[];
  evidence: Obj;
  suggested_next: { id: number; name: string; weight: number }[];
  tool_guard?: { tool: string; args_pattern: string; action: string };
  sensor_hook?: { event_type: string; tool?: string; match_pattern: string; jev_question?: string; jev_threshold?: number };
  policy_trigger?: { action_type: string; action_payload: Obj; cooldown_hours: number; last_fired_at?: string | null; requires_approval: number };
  updated_at: string;
}

export interface ReviewSnapshotItem {
  id: number;
  entity_type: "concept" | "policy" | "l3b_patch" | "wiki_proposal";
  entity_key: string;
  action_kind: string;
  review_mode: "post_commit" | "pre_approval";
  status: "pending" | "approved" | "rolled_back" | "rejected";
  title: string;
  rationale: string;
  before: Obj | null;
  after: Obj;
  evidence: Obj;
  wiki_ref?: string | null;
  created_at: string;
  resolved_at?: string | null;
}

export interface ResearchAgendaItem {
  agenda_id: string;
  source_concept: string;
  target_id?: string | null;
  agenda_type: string;
  priority: number;
  summary: string;
  payload: Obj;
  status: "OPEN" | "IN_PROGRESS" | "DONE" | "DISMISSED";
  wiki_ref?: string | null;
  created_at: string;
  updated_at: string;
}

export interface MemoryOverview {
  db_path: string;
  counts: MemoryCounts;
  concepts: MemoryConcept[];
  transitions: { from_concept_id: number; from_name: string; to_concept_id: number; to_name: string; weight: number }[];
  inhibitions: { sensor_concept_id: number; sensor_name: string; sensor_active: number; guard_concept_id: number; guard_name: string }[];
  composes?: { sensor_concept_id: number; sensor_name: string; target_concept_id: number; target_name: string; order_index: number }[];
  reviews?: ReviewSnapshotItem[];
  agendas?: ResearchAgendaItem[];
  recent_hook_events: { id: number; event_type: string; tool?: string; concept_name?: string; decision: string; detail: string; created_at: string }[];
  jev: { enabled: boolean; base_url: string; model: string; protocol: string; source: string };
}

export interface StrategyPolicy {
  gen_eval_slot_ratio: number;
  explore_share: number;
  ucb_c: number;
  cluster_cap_frac: number;
  noise_band: number;
  stagnant_limit: number;
  promote_min_ipsae: number;
  engine_weights: Record<string, number>;
}

export interface EngineScorecard {
  mode: string;
  display_name: string;
  compute_stage: "gen" | "eval";
  environment: string;
  molecule_types: string[];
  active_arms: number;
  total_arms: number;
  targets_covered: string[];
  candidates: number;
  l0_keep: number;
  predictions: number;
  strong_hits: number;
  avg_ipsae: number | null;
  max_ipsae: number | null;
  fail_sig_rate: number;
  gpu_hours: number;
  ctrl_norm_mean: number | null;
  efficiency_per_gpu_h: number | null;
  kb_path: string;
}

export interface EvolutionProposalItem {
  proposal_id: string;
  parent_proposal_id?: string | null;
  category: string;
  target_id?: string | null;
  trigger_metric: string;
  hypothesis: string;
  changed_files: string[];
  before_metrics: Obj;
  after_metrics: Obj;
  pareto: Obj;
  gate_a_pass: number;
  gate_b_pass: number;
  wiki_ref?: string | null;
  review_snapshot_id?: number | null;
  commit_sha?: string | null;
  status: string;
  created_at: string;
}

export interface WikiTreeNote {
  path: string;
  folder: string;
  title: string;
  type: string;
  targets: string[];
  tags: string[];
  horon_refs: string[];
  links_out: string[];
  line_count: number;
  status: string;
  updated: string;
}

export interface WikiTreeResponse {
  vault_dir: string;
  sync: { indexed: number; skipped: number; removed: number; total_files: number };
  stats: { files: number; passages: number; links: number };
  notes: WikiTreeNote[];
}

export interface WikiNoteResponse {
  note: {
    path: string;
    abs_path: string;
    title: string;
    type: string;
    frontmatter: Obj;
    targets: string[];
    tags: string[];
    horon_refs: string[];
    links: { target: string; label: string }[];
    line_count: number;
    range: [number, number];
    content: string;
  };
  links: {
    path: string;
    outgoing: { dst_target: string; dst_path: string | null; label: string }[];
    backlinks: { src_path: string; title: string; label: string }[];
  };
}

export interface WikiSearchHit {
  passage_id: number;
  path: string;
  title: string;
  type: string;
  heading: string;
  line_start: number;
  line_end: number;
  snippet: string;
  score: number;
  hop: number;
  via: string;
  targets: string[];
  tags: string[];
  horon_refs: string[];
}

export interface WikiSearchResult {
  query: string;
  engine: string;
  model?: string | null;
  fallback_reason?: string | null;
  hops: number;
  expanded_terms: string[];
  hits: WikiSearchHit[];
}

export interface RecallHit {
  id: number;
  name: string;
  kind: string;
  role: string;
  target_id?: string | null;
  score: number;
  hop: number;
  when_to_read: string;
  content: string;
  tags: string[];
  suggested_next?: { id: number; name: string; weight: number }[];
}

export interface RecallResult {
  query: string;
  engine: string;
  model?: string | null;
  fallback_reason?: string | null;
  hops: number;
  hits: RecallHit[];
}

export interface TelemetryPayload {
  snapshots: {
    snap_id: number;
    window_start: string;
    window_end: string;
    gpu_useful_ratio: number;
    queue_starve_sec: number;
    tokens_total: number;
    valid_eval_count: number;
    tokens_per_eval: number;
    disk_used_gb: number;
    db_write_p99_ms: number;
  }[];
  events: {
    event_id: number;
    layer: string;
    target_id?: string | null;
    trigger_metric: string;
    before_json: string;
    after_json: string;
    verification_status: string;
    created_at: string;
  }[];
  offline_triggers: {
    should_trigger: boolean;
    reason?: string;
    triggers?: string[];
  };
}

export interface ClusterSnapshot {
  source: string;
  hub_url?: string;
  hub_reachable: boolean;
  gpus: Obj[];
  pools: Obj[];
}

export interface LocalSettingsPayload {
  compute_hub_url: string;
  worker_max_concurrent: number;
  worker_interval_sec: number;
  jev_enabled: boolean;
  jev_base_url: string;
  jev_model: string;
  wiki_vault_dir?: string;
  director_enabled?: boolean;
  director_cooldown_minutes?: number;
  director_max_runs_per_day?: number;
  director_min_new_evals?: number;
  director_turn_timeout_sec?: number;
  director_model?: string;
  has_env_file?: boolean;
  settings_path?: string;
}

export interface DirectorGate {
  should_wake: boolean;
  block_reason?: string | null;
  triggers: string[];
  trigger_reason: string;
  enabled: boolean;
  rsi_alerts?: string[];
  metrics: {
    total_predictions: number;
    new_evals_since_watermark: number;
    min_new_evals: number;
    open_agendas: number;
    idle_targets: string[];
    new_idle_targets?: string[];
    free_eligible_gpus: number;
    min_idle_gpus: number;
    new_converged_arms: number;
    runs_24h: number;
    max_runs_per_day: number;
    tokens_24h: number;
    rolling_tokens_per_eval: number;
    max_tokens_per_eval: number;
    token_efficiency_warn?: boolean;
    cooldown_minutes: number;
    cooldown_remaining_min: number;
    avg_tokens_per_turn?: number;
    avg_tool_calls?: number;
  };
}

export interface DirectorRunItem {
  run_id: string;
  status: string;
  trigger_reason: string;
  conclusion: string;
  actions: {
    new_arms?: string[];
    touched_wiki?: string[];
    concepts_delta?: number;
    agendas_closed?: number;
    tool_calls?: string[];
    reported_actions?: string[];
  };
  tokens_input: number;
  tokens_output: number;
  tokens_total: number;
  duration_sec: number;
  exit_code?: number | null;
  log_relpath?: string | null;
  started_at: string;
  finished_at?: string | null;
}

export interface DirectorStatusPayload {
  gate: DirectorGate;
  runs: DirectorRunItem[];
}

export function assetUrl(relpath: string): string {
  return `/api/flywheel/asset?path=${encodeURIComponent(relpath)}`;
}

export async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.error) msg = String(body.error);
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export async function postJson<T>(url: string, payload: unknown): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    cache: "no-store",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.error) msg = String(body.error);
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export function useApiResource<T>(url: string | null, refreshMs = 12000, epoch = 0) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(Boolean(url));
  const [error, setError] = useState("");

  const load = useCallback(async (signal?: AbortSignal) => {
    if (!url) return;
    try {
      const out = await fetchJson<T>(url, signal);
      if (!signal?.aborted) {
        setData(out);
        setError("");
      }
    } catch (e) {
      if (!signal?.aborted) {
        setError(e instanceof Error ? e.message : "读取失败");
      }
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, [url]);

  useEffect(() => {
    if (!url) {
      setLoading(false);
      return;
    }
    const ctrl = new AbortController();
    setLoading((prev) => (data ? prev : true));
    void load(ctrl.signal);
    if (!refreshMs) return () => ctrl.abort();
    const timer = window.setInterval(() => {
      if (typeof document === "undefined" || !document.hidden) {
        void load(ctrl.signal);
      }
    }, refreshMs);
    return () => {
      ctrl.abort();
      window.clearInterval(timer);
    };
  }, [url, refreshMs, epoch, load]);

  return { data, loading, error, refresh: () => void load() };
}

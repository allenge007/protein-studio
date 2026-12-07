import { useCallback, useEffect, useRef, useState } from "react";
import type { Obj } from "./domain";

export type TimeWindow = "6h" | "24h" | "72h" | "all";

export interface TargetSummary {
  target_id: string;
  molecule_type: string;
  calibrated_vram_gb?: number | null;
  ctrl_ipsae_min?: number | null;
  best_single?: number | null;
  best_floor?: number | null;
  best_partial_floor?: number | null;
  active_arms: number;
  candidates: number;
  unique_sequences?: number;
  ctrl_ratio?: number | null;
  with_cif?: number;
  with_pae?: number;
  l0_count?: number;
  len_min?: number;
  len_max?: number;
}

export interface StageCountPair {
  running: number;
  queued: number;
}

export interface ActiveJobsByStage {
  total: StageCountPair;
  by_stage: {
    generation: StageCountPair;
    referee_eval: StageCountPair;
    other: StageCountPair;
  };
  by_target: Record<
    string,
    StageCountPair & {
      generation: StageCountPair;
      referee_eval: StageCountPair;
      other: StageCountPair;
    }
  >;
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
  workspace_name?: string;
  counts: {
    candidates: number;
    unique_sequences?: number;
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
  active_jobs_by_stage?: ActiveJobsByStage;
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
  cluster_source?: "assigned" | "family_fallback";
  seq_key?: string;
  candidate_id: string;
  arm_id: string;
  engine_mode?: string;
  seq_len: number;
  n_seeds: number;
  is_verified_floor?: boolean;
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

export interface SequenceRow {
  seq_key: string;
  seq_sha256: string;
  target_id: string;
  rep_candidate_id: string;
  candidate_id: string;
  arm_id: string;
  engine_mode: string;
  arms: string[];
  engine_modes: string[];
  cluster_id?: string | null;
  family_root: string;
  parent_cid?: string | null;
  parent_seq_key?: string | null;
  parent_backbone_id: string;
  mutations: string[];
  length_delta?: number | null;
  sequence: string;
  seq_len: number;
  alias_count: number;
  t0_pass_alias_count: number;
  rejected_alias_count: number;
  t0_pass: number;
  rejection_reasons_list: string[];
  diagnostic_sig?: string | null;
  retention_tier: string;
  has_cif: boolean;
  has_pae: boolean;
  cif_relpath?: string | null;
  pae_u8_relpath?: string | null;
  n_seeds: number;
  n_official_seeds: number;
  seeds_present: number[];
  eval_tier: "FLOOR_5S" | "PARTIAL" | "SINGLE" | "UNSCORED" | "AUDIT";
  is_verified_floor: boolean;
  seed_conflict: boolean;
  floor?: number | null;
  partial_worst?: number | null;
  ipsae_worst?: number | null;
  ipsae_mean?: number | null;
  ipsae_best?: number | null;
  single_best?: number | null;
  plddt_mean?: number | null;
  g3_status: string;
  max_peak_vram_mb?: number | null;
  avg_inference_sec?: number | null;
  first_seen: string;
  last_seen: string;
  last_scored_at?: string | null;
}

export interface SequencesResponse {
  target_id: string | null;
  view: string;
  sort: string;
  total_matched: number;
  counts: {
    verified: number;
    single: number;
    unscored: number;
    audit: number;
    total_unique: number;
  };
  sequences: SequenceRow[];
}

export interface SequenceAliasRow {
  candidate_id: string;
  arm_id: string;
  engine_mode: string;
  generation_round: number;
  t0_pass: boolean;
  rejection_reasons_list: string[];
  diagnostic_sig?: string | null;
  retention_tier: string;
  has_cif: boolean;
  has_pae: boolean;
  created_at: string;
}

export interface SequenceDetail {
  seq_key: string;
  seq_sha256: string;
  eval_tier: "FLOOR_5S" | "PARTIAL" | "SINGLE" | "UNSCORED" | "AUDIT";
  is_verified_floor: boolean;
  n_seeds: number;
  n_official_seeds: number;
  floor?: number | null;
  partial_worst?: number | null;
  single_best?: number | null;
  cluster_id?: string | null;
  mutations: string[];
  length_delta?: number | null;
  candidate: CandidateRow & { cdr1?: string; cdr2?: string; cdr3?: string; seq_key?: string };
  target?: Obj | null;
  predictions: (PredictionRow & { g3_status?: string; source_candidate_id?: string; seed_conflict?: boolean })[];
  aliases: SequenceAliasRow[];
  parent?: {
    candidate_id: string;
    seq_key: string;
    arm_id: string;
    cluster_id?: string | null;
    n_seeds: number;
    floor?: number | null;
    single_best?: number | null;
  } | null;
  children: {
    candidate_id: string;
    seq_key: string;
    arm_id: string;
    generation_round: number;
    retention_tier: string;
    mutations: string[];
    length_delta?: number | null;
    n_seeds: number;
    is_verified_floor: boolean;
    floor?: number | null;
    single_best?: number | null;
  }[];
}

export interface ProgressStaircasePoint {
  ts: string;
  floor: number;
  seq_key?: string | null;
  candidate_id?: string;
  arm_id?: string;
  engine_mode?: string;
  baseline?: boolean;
  terminal?: boolean;
}

export interface ProgressScatterPoint {
  ts: string;
  score: number;
  n_seeds: number;
  is_floor: boolean;
  engine_mode: string;
  arm_id: string;
  seq_key: string;
  candidate_id: string;
}

export interface ArmLeaderboardRow {
  arm_id: string;
  engine_mode: string;
  status: string;
  round_idx: number;
  best_floor?: number | null;
  best_single?: number | null;
  delta_floor_window?: number | null;
  last_improvement_at?: string | null;
  gpu_hours: number;
  floor_gain_per_gpu_h?: number | null;
  window_evals: number;
}

export interface TargetProgressRow {
  target_id: string;
  molecule_type: string;
  ctrl_ipsae_min?: number | null;
  best_floor_now?: number | null;
  best_floor_at_window_start?: number | null;
  delta?: number | null;
  noise_band: number;
  status: "BREAKTHROUGH" | "CLIMBING" | "PLATEAU" | "STALLED" | "DORMANT";
  last_improvement_at?: string | null;
  hours_since_improvement?: number | null;
  active_arms: number;
  window_evals: number;
  new_verified_5seed: number;
  new_unique_seqs: number;
  staircase: ProgressStaircasePoint[];
  window_staircase: ProgressStaircasePoint[];
  scatter_points?: ProgressScatterPoint[];
  arm_leaderboard?: ArmLeaderboardRow[];
}

export interface ProgressPayload {
  window: TimeWindow;
  cutoff_at?: string | null;
  generated_at: string;
  noise_band: number;
  summary: {
    window_evals: number;
    new_verified_5seed: number;
    new_unique_seqs: number;
    breakthrough_targets: string[];
    stalled_targets: string[];
  };
  targets: TargetProgressRow[];
}

export interface ChangeEventRow {
  id: string;
  occurred_at: string;
  kind: "BREAKTHROUGH" | "RSI_EVENT" | "DIRECTOR_RUN" | "REVIEW";
  source: string;
  target_id?: string | null;
  seq_key?: string | null;
  title: string;
  detail: string;
}

export interface ChangesPayload {
  window: TimeWindow;
  generated_at: string;
  events: ChangeEventRow[];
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
  candidate_rows?: number;
  unique_sequences?: number;
  scored_sequences?: number;
  l0_keep: number;
  predictions: number;
  prediction_rows?: number;
  strong_hits: number;
  strong_sequences?: number;
  prediction_strong_hits?: number;
  verified_floor_sequences?: number;
  strong_hit_rate?: number;
  avg_ipsae: number | null;
  avg_sequence_ipsae?: number | null;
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
  window?: TimeWindow;
  bucket_sec?: number;
  total_raw?: number;
  first_ts?: string | null;
  last_ts?: string | null;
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
  hub_error?: string | null;
  stale?: boolean;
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

export class ApiHttpError extends Error {
  readonly status: number;
  readonly retryable: boolean;

  constructor(status: number, message: string, retryable = false) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
    this.retryable = retryable;
  }
}

export async function fetchJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { cache: "no-store", signal });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    let retryable = false;
    try {
      const body = await res.json();
      if (body?.error) msg = String(body.error);
      retryable = Boolean(body?.retryable);
    } catch {
      // ignore non-json error body
    }
    throw new ApiHttpError(res.status, msg, retryable);
  }
  return (await res.json()) as T;
}

let _cachedCsrfToken: string | null = null;
let _csrfPromise: Promise<string | null> | null = null;

async function ensureCsrfToken(): Promise<string | null> {
  if (_cachedCsrfToken) return _cachedCsrfToken;
  if (!_csrfPromise) {
    _csrfPromise = fetch("/api/health", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : null))
      .then((body) => {
        const tok = typeof body?.csrf_token === "string" ? body.csrf_token : null;
        if (tok) _cachedCsrfToken = tok;
        return tok;
      })
      .catch(() => null)
      .finally(() => {
        _csrfPromise = null;
      });
  }
  return _csrfPromise;
}

export async function postJson<T>(url: string, payload: unknown): Promise<T> {
  const send = async (tok: string | null) => {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (tok) headers["X-Studio-Token"] = tok;
    return fetch(url, {
      method: "POST",
      cache: "no-store",
      headers,
      body: JSON.stringify(payload),
    });
  };
  let tok = await ensureCsrfToken();
  let res = await send(tok);
  // If server restarted and rotated token, refresh token once and retry
  if (res.status === 403) {
    _cachedCsrfToken = null;
    tok = await ensureCsrfToken();
    if (tok) res = await send(tok);
  }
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

// Shared URL-deduplicated query cache + global freshness tracker
interface QueryCacheEntry {
  data: unknown;
  error: string;
  errorStatus: number | null;
  errorRetryable: boolean;
  loading: boolean;
  lastUpdated: number | null;
  inflight: Promise<void> | null;
  pendingRefetch: boolean;
  requestSeq: number;
  subscribers: Set<() => void>;
  timer: number | null;
  intervalMs: number;
  lastEpoch: number;
}

const _queryCache = new Map<string, QueryCacheEntry>();
const _freshnessListeners = new Set<() => void>();
let _globalLastUpdated: number | null = null;
let _globalStaleError = "";

function _notifyFreshness() {
  for (const fn of _freshnessListeners) fn();
}

function _recomputeGlobalStaleError() {
  let err = "";
  for (const entry of _queryCache.values()) {
    if (entry.subscribers.size > 0 && entry.error) {
      err = entry.error;
      break;
    }
  }
  _globalStaleError = err;
}

export function clearApiCacheForTests() {
  for (const entry of _queryCache.values()) {
    if (entry.timer !== null) window.clearInterval(entry.timer);
  }
  _queryCache.clear();
  _cachedCsrfToken = null;
  _globalLastUpdated = null;
  _globalStaleError = "";
}

export function useGlobalFreshness() {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    const bump = () => setTick((t) => t + 1);
    _freshnessListeners.add(bump);
    const id = window.setInterval(bump, 5000);
    return () => {
      _freshnessListeners.delete(bump);
      window.clearInterval(id);
    };
  }, []);
  void tick;
  const ageSec = _globalLastUpdated !== null ? Math.max(0, Math.round((Date.now() - _globalLastUpdated) / 1000)) : null;
  return { lastUpdated: _globalLastUpdated, ageSec, staleError: _globalStaleError };
}

function _ensureEntry(url: string): QueryCacheEntry {
  let entry = _queryCache.get(url);
  if (!entry) {
    entry = {
      data: null,
      error: "",
      errorStatus: null,
      errorRetryable: false,
      loading: true,
      lastUpdated: null,
      inflight: null,
      pendingRefetch: false,
      requestSeq: 0,
      subscribers: new Set(),
      timer: null,
      intervalMs: 0,
      lastEpoch: -1,
    };
    _queryCache.set(url, entry);
  }
  return entry;
}

function _emitEntry(entry: QueryCacheEntry) {
  for (const cb of entry.subscribers) cb();
}

function _extractStalePayloadError(out: unknown): string {
  if (!out || typeof out !== "object" || Array.isArray(out)) return "";
  const rec = out as Record<string, unknown>;
  const hubErr = typeof rec.hub_error === "string" ? rec.hub_error.trim() : "";
  const isCachedSource =
    rec.source === "compute_hub_cached" || rec.source === "cached_snapshot";
  let poolProbeErr = "";
  if (Array.isArray(rec.pools)) {
    const errs: string[] = [];
    for (const p of rec.pools) {
      if (!p || typeof p !== "object") continue;
      const poolRec = p as Record<string, unknown>;
      if (String(poolRec.mode || "").toLowerCase() === "disabled") continue;
      const perr = typeof poolRec.probe_error === "string" ? poolRec.probe_error.trim() : "";
      if (perr) {
        errs.push(`${String(poolRec.provider_id || poolRec.kind || "pool")}: ${perr}`);
      }
    }
    if (errs.length > 0) poolProbeErr = `pool probe_error (${errs.join("; ")})`;
  }
  if (rec.stale === true || isCachedSource || hubErr.length > 0 || poolProbeErr.length > 0) {
    return hubErr || poolProbeErr || "算力中心当前返回缓存快照（实时查询未成功）";
  }
  return "";
}

function _fetchEntry(url: string, entry: QueryCacheEntry, force = false): Promise<void> {
  if (entry.inflight) {
    if (force) entry.pendingRefetch = true;
    return entry.inflight;
  }
  entry.pendingRefetch = false;
  if (entry.data === null) {
    entry.loading = true;
    _emitEntry(entry);
  }
  const seq = ++entry.requestSeq;
  let run!: Promise<void>;
  run = fetchJson<unknown>(url)
    .then((out) => {
      if (seq !== entry.requestSeq || entry.pendingRefetch) return;
      entry.data = out;
      const payloadErr = _extractStalePayloadError(out);
      if (payloadErr) {
        entry.error = payloadErr;
        entry.errorStatus = null;
        entry.errorRetryable = false;
      } else {
        entry.error = "";
        entry.errorStatus = null;
        entry.errorRetryable = false;
        entry.lastUpdated = Date.now();
        _globalLastUpdated = entry.lastUpdated;
      }
      _recomputeGlobalStaleError();
      _notifyFreshness();
    })
    .catch((e) => {
      if (seq !== entry.requestSeq || entry.pendingRefetch) return;
      const msg = e instanceof Error ? e.message : "读取失败";
      entry.error = msg;
      entry.errorStatus = e instanceof ApiHttpError ? e.status : null;
      entry.errorRetryable = e instanceof ApiHttpError ? e.retryable : false;
      if (entry.errorStatus === 404) {
        entry.data = null;
      }
      _recomputeGlobalStaleError();
      _notifyFreshness();
    })
    .finally(() => {
      if (entry.inflight === run) {
        entry.inflight = null;
      }
      if (entry.pendingRefetch) {
        entry.pendingRefetch = false;
        if (entry.subscribers.size > 0) {
          void _fetchEntry(url, entry, false);
          return;
        }
        entry.lastEpoch = -1;
      }
      entry.loading = false;
      _emitEntry(entry);
    });
  entry.inflight = run;
  return run;
}

export function useApiResource<T>(
  url: string | null,
  refreshMs = 12000,
  epoch = 0,
  options?: { revalidateOnMount?: boolean },
) {
  const [, setVersion] = useState(0);
  const mountedRef = useRef(true);
  const revalidateOnMount = Boolean(options?.revalidateOnMount ?? refreshMs === 0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!url) return;
    const entry = _ensureEntry(url);
    const onUpdate = () => {
      if (mountedRef.current) setVersion((v) => v + 1);
    };
    entry.subscribers.add(onUpdate);
    if (entry.error) {
      _recomputeGlobalStaleError();
      _notifyFreshness();
    }

    // Fetch immediately on mount/miss/epoch change, or revalidate one-shot resources
    const epochChanged = entry.lastEpoch !== epoch;
    const needsFetch = entry.data === null || epochChanged || revalidateOnMount;
    entry.lastEpoch = epoch;
    if (needsFetch) {
      void _fetchEntry(url, entry, epochChanged || revalidateOnMount);
    } else {
      onUpdate();
    }

    // Deduplicated shared polling timer per URL
    if (refreshMs > 0) {
      const targetMs = entry.intervalMs > 0 ? Math.min(entry.intervalMs, refreshMs) : refreshMs;
      if (entry.timer === null || targetMs < entry.intervalMs) {
        if (entry.timer !== null) window.clearInterval(entry.timer);
        entry.intervalMs = targetMs;
        entry.timer = window.setInterval(() => {
          if (typeof document === "undefined" || !document.hidden) {
            void _fetchEntry(url, entry);
          }
        }, targetMs);
      }
    }

    return () => {
      entry.subscribers.delete(onUpdate);
      _recomputeGlobalStaleError();
      _notifyFreshness();
      if (entry.subscribers.size === 0 && entry.timer !== null) {
        window.clearInterval(entry.timer);
        entry.timer = null;
        entry.intervalMs = 0;
      }
    };
  }, [url, refreshMs, epoch, revalidateOnMount]);

  const entry = url ? _queryCache.get(url) : undefined;
  const refresh = useCallback(() => {
    if (!url) return;
    const e = _ensureEntry(url);
    void _fetchEntry(url, e, true);
  }, [url]);

  return {
    data: (entry?.data as T | null) ?? null,
    loading: url ? (entry ? entry.loading && entry.data === null : true) : false,
    error: entry?.error ?? "",
    errorStatus: entry?.errorStatus ?? null,
    errorRetryable: entry?.errorRetryable ?? false,
    stale: Boolean(entry?.error && entry?.data !== null),
    lastUpdated: entry?.lastUpdated ?? null,
    refresh,
  };
}

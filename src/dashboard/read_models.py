"""Pure read-only analytical read models for Protein Studio Dashboard.

All functions in this module perform SELECT-only queries (compatible with SQLite mode=ro)
and never touch Hermetic Referee modules or mutate candidate/prediction audit rows.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any

from src.core.store import FLOOR_MIN_SEEDS, OFFICIAL_SEEDS, FlywheelStore, utc_now
from src.memory.store import MemoryStore
from src.rsi.policy import load_strategy_policy
from src.worker.engine_registry import GEN_JOB_KINDS, is_eval_job_kind, normalize_engine_mode

_PROGRESS_CACHE: OrderedDict[tuple[Any, ...], tuple[float, tuple[int, int, int, int], dict[str, Any]]] = OrderedDict()
_PROGRESS_CACHE_LOCK = threading.Lock()
_PROGRESS_TTL_SEC = 30.0
_PROGRESS_CACHE_MAX_ENTRIES = 64


def _db_version_signature(db_path: Path) -> tuple[int, int, int, int]:
    try:
        st_db = db_path.stat()
        db_sig = (int(st_db.st_mtime_ns), int(st_db.st_size))
    except OSError:
        db_sig = (0, 0)
    try:
        st_wal = Path(f"{db_path}-wal").stat()
        wal_sig = (int(st_wal.st_mtime_ns), int(st_wal.st_size))
    except OSError:
        wal_sig = (0, 0)
    return (*db_sig, *wal_sig)

WINDOW_HOURS: dict[str, float | None] = {
    "6h": 6.0,
    "24h": 24.0,
    "72h": 72.0,
    "all": None,
}


def parse_window_param(raw: str | None, default: str = "24h") -> tuple[str, str | None, datetime]:
    """Return (canonical_window, cutoff_iso_or_none, now_utc)."""
    key = str(raw or default).strip().lower()
    if key not in WINDOW_HOURS:
        key = default
    now = datetime.now(timezone.utc)
    hours = WINDOW_HOURS[key]
    if hours is None:
        return key, None, now
    cutoff = (now - timedelta(hours=hours)).isoformat()
    return key, cutoff, now


def _parse_iso_ts(val: str | None) -> float | None:
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _compute_mutations(parent_seq: str | None, child_seq: str | None, max_show: int = 12) -> tuple[list[str], int | None]:
    """Return (mutation_labels, length_delta). For equal-length strings give 1-based substitutions."""
    if not parent_seq or not child_seq:
        return [], None
    p = str(parent_seq).strip().upper()
    c = str(child_seq).strip().upper()
    if not p or not c or p == c:
        return [], 0
    if len(p) != len(c):
        return [], len(c) - len(p)
    muts = [f"{a}{idx}{b}" for idx, (a, b) in enumerate(zip(p, c), 1) if a != b]
    return muts[:max_show], 0


def build_active_jobs_by_stage(store: FlywheelStore) -> dict[str, Any]:
    """Compute exact full-table QUEUED/RUNNING job counts by stage and target from one read snapshot."""
    rows = store.query_all(
        """
        SELECT job_id, arm_id, target_id, status, payload_json
        FROM gpu_jobs
        WHERE status IN ('QUEUED', 'DISPATCHING', 'RUNNING')
        """
    )
    total = {"running": 0, "queued": 0, "hub_waiting": 0}
    by_stage: dict[str, dict[str, int]] = {
        "generation": {"running": 0, "queued": 0},
        "referee_eval": {"running": 0, "queued": 0},
        "other": {"running": 0, "queued": 0},
    }
    by_target: dict[str, dict[str, Any]] = {}
    _HUB_WAITING_STATES = {"QUEUED", "DISPATCHING", "ENV_PREPARING", "SUBMITTING"}

    for r in rows:
        raw_st = str(r["status"]).upper()
        tid = str(r["target_id"] or "")
        try:
            payload = json.loads(r.get("payload_json") or "{}")
        except json.JSONDecodeError:
            payload = {}
        hub_st = str(payload.get("hub_status") or "").upper()
        if raw_st == "RUNNING" and hub_st in _HUB_WAITING_STATES:
            st = "queued"
            total["hub_waiting"] += 1
        elif raw_st == "RUNNING":
            st = "running"
        else:
            st = "queued"
        kind = str(payload.get("kind") or "")
        if is_eval_job_kind(kind):
            stage = "referee_eval"
        elif kind in GEN_JOB_KINDS:
            stage = "generation"
        else:
            stage = "other"

        total[st] += 1
        by_stage[stage][st] += 1
        t_slot = by_target.setdefault(
            tid,
            {
                "running": 0,
                "queued": 0,
                "generation": {"running": 0, "queued": 0},
                "referee_eval": {"running": 0, "queued": 0},
                "other": {"running": 0, "queued": 0},
            },
        )
        t_slot[st] += 1
        t_slot[stage][st] += 1

    return {
        "total": total,
        "by_stage": by_stage,
        "by_target": by_target,
    }


def _aggregate_sequences_for_target(
    store: FlywheelStore,
    target_id: str | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Aggregate all candidate rows and cross-alias predictions by unique (target_id, seq_sha256)."""
    where = "WHERE c.target_id = ?" if target_id else ""
    params: tuple[Any, ...] = (target_id,) if target_id else ()

    cand_rows = store.query_all(
        f"""
        SELECT c.candidate_id, c.target_id, c.arm_id, c.parent_cid, c.parent_backbone_id,
               c.cluster_id, c.seq_sha256, c.sequence, LENGTH(c.sequence) AS seq_len,
               c.generation_round, c.t0_pass, c.rejection_reasons, c.diagnostic_sig,
               c.retention_tier, c.cif_relpath, c.pae_u8_relpath, c.created_at,
               a.engine_mode
        FROM candidates c
        LEFT JOIN arms a ON a.arm_id = c.arm_id
        {where}
        ORDER BY c.created_at ASC, c.candidate_id ASC
        """,
        params,
    )
    if not cand_rows:
        return [], {"verified": 0, "single": 0, "unscored": 0, "audit": 0, "total_unique": 0}

    pred_where = "WHERE c.target_id = ? AND p.ipsae_min IS NOT NULL" if target_id else "WHERE p.ipsae_min IS NOT NULL"
    pred_rows = store.query_all(
        f"""
        SELECT p.prediction_id, p.candidate_id, p.protocol_digest, p.seed, p.tier,
               p.ipsae_min, p.ipsae_t_to_b, p.ipsae_b_to_t, p.ipsae_max,
               p.plddt_binder, p.plddt_complex, p.assembly_status, p.glycan_min_dist_a,
               p.clash_pairs, p.independent_delta, p.peak_vram_mb, p.inference_sec, p.created_at,
               c.target_id, c.seq_sha256
        FROM predictions p
        JOIN candidates c ON c.candidate_id = p.candidate_id
        {pred_where}
        ORDER BY p.created_at DESC, p.prediction_id ASC
        """,
        params,
    )

    cid_to_seq_info: dict[str, tuple[str, str, str]] = {}
    groups: dict[tuple[str, str], dict[str, Any]] = {}

    for r in cand_rows:
        tid = str(r["target_id"])
        sha = str(r["seq_sha256"])
        cid = str(r["candidate_id"])
        seq = str(r["sequence"] or "")
        cid_to_seq_info[cid] = (tid, sha, seq)
        gkey = (tid, sha)
        g = groups.get(gkey)
        try:
            reasons = json.loads(r.get("rejection_reasons") or "[]")
        except json.JSONDecodeError:
            reasons = []
        has_cif = bool(r.get("cif_relpath"))
        has_pae = bool(r.get("pae_u8_relpath"))
        t0_ok = bool(int(r.get("t0_pass") or 0))
        cl = str(r.get("cluster_id") or "").strip()
        parent_cid = str(r.get("parent_cid") or "").strip() or None
        emode = normalize_engine_mode(r.get("engine_mode") or "SEED") if r.get("engine_mode") else "SEED"

        if g is None:
            g = {
                "seq_key": sha[:10],
                "seq_sha256": sha,
                "target_id": tid,
                "sequence": seq,
                "seq_len": int(r["seq_len"] or len(seq)),
                "cluster_id": cl or None,
                "parent_cid": parent_cid,
                "parent_backbone_id": str(r.get("parent_backbone_id") or cid),
                "arms": [],
                "engine_modes": [],
                "first_seen": str(r["created_at"]),
                "last_seen": str(r["created_at"]),
                "alias_count": 0,
                "t0_pass_alias_count": 0,
                "rejected_alias_count": 0,
                "rejection_reasons_set": set(),
                "diagnostic_sig": r.get("diagnostic_sig"),
                "retention_tier": str(r.get("retention_tier") or "AUDIT_ONLY"),
                "has_cif": has_cif,
                "has_pae": has_pae,
                "cif_relpath": r.get("cif_relpath"),
                "pae_u8_relpath": r.get("pae_u8_relpath"),
                "rep_candidate_id": cid,
                "rep_arm_id": str(r["arm_id"]),
                "rep_engine_mode": emode,
                "_rep_rank": (1 if has_cif else 0, 1 if t0_ok else 0, 1 if r.get("retention_tier") == "L0_KEEP" else 0),
                "aliases_brief": [],
                "seed_latest": {},  # seed -> pred row
                "seed_scores_seen": {},  # seed -> list[float]
                "pred_count_by_cid": {},
                "last_scored_at": None,
                "max_peak_vram_mb": None,
                "inference_secs": [],
                "plddt_vals": [],
            }
            groups[gkey] = g

        g["alias_count"] += 1
        if t0_ok:
            g["t0_pass_alias_count"] += 1
        else:
            g["rejected_alias_count"] += 1
        for rsn in reasons:
            g["rejection_reasons_set"].add(str(rsn))
        arm_id = str(r["arm_id"])
        if arm_id not in g["arms"]:
            g["arms"].append(arm_id)
        if emode not in g["engine_modes"]:
            g["engine_modes"].append(emode)
        if str(r["created_at"]) > g["last_seen"]:
            g["last_seen"] = str(r["created_at"])
        if not g["cluster_id"] and cl:
            g["cluster_id"] = cl
        if not g["parent_cid"] and parent_cid:
            g["parent_cid"] = parent_cid
        if not g["diagnostic_sig"] and r.get("diagnostic_sig"):
            g["diagnostic_sig"] = r.get("diagnostic_sig")
        if r.get("retention_tier") == "L0_KEEP":
            g["retention_tier"] = "L0_KEEP"
        if has_cif and not g["cif_relpath"]:
            g["cif_relpath"] = r.get("cif_relpath")
            g["has_cif"] = True
        if has_pae and not g["pae_u8_relpath"]:
            g["pae_u8_relpath"] = r.get("pae_u8_relpath")
            g["has_pae"] = True

        cand_rank = (1 if has_cif else 0, 1 if t0_ok else 0, 1 if r.get("retention_tier") == "L0_KEEP" else 0)
        if cand_rank > g["_rep_rank"]:
            g["_rep_rank"] = cand_rank
            g["rep_candidate_id"] = cid
            g["rep_arm_id"] = arm_id
            g["rep_engine_mode"] = emode

    # Attach predictions across all aliases
    for p in pred_rows:
        gkey = (str(p["target_id"]), str(p["seq_sha256"]))
        g = groups.get(gkey)
        if g is None:
            continue
        seed = int(p["seed"])
        val = float(p["ipsae_min"])
        pcid = str(p["candidate_id"])
        g["pred_count_by_cid"][pcid] = g["pred_count_by_cid"].get(pcid, 0) + 1
        g["seed_scores_seen"].setdefault(seed, []).append(val)
        if seed not in g["seed_latest"]:
            g["seed_latest"][seed] = p
            if p.get("plddt_binder") is not None:
                g["plddt_vals"].append(float(p["plddt_binder"]))
            if p.get("inference_sec") is not None:
                g["inference_secs"].append(float(p["inference_sec"]))
            if p.get("peak_vram_mb") is not None:
                v = float(p["peak_vram_mb"])
                g["max_peak_vram_mb"] = v if g["max_peak_vram_mb"] is None else max(g["max_peak_vram_mb"], v)
        ts = str(p.get("created_at") or "")
        if ts and (g["last_scored_at"] is None or ts > g["last_scored_at"]):
            g["last_scored_at"] = ts

    # Resolve parent sequences & finalize records
    out: list[dict[str, Any]] = []
    counts = {"verified": 0, "single": 0, "unscored": 0, "audit": 0, "total_unique": len(groups)}

    for g in groups.values():
        seed_latest: dict[int, dict[str, Any]] = g["seed_latest"]
        official_present = [s for s in OFFICIAL_SEEDS if s in seed_latest]
        all_seeds_present = sorted(seed_latest.keys())
        n_official = len(official_present)
        n_seeds = n_official if n_official > 0 else len(all_seeds_present)
        active_seeds = official_present if n_official > 0 else all_seeds_present
        active_vals = [float(seed_latest[s]["ipsae_min"]) for s in active_seeds]

        seed_conflict = any(
            (max(vals) - min(vals)) > 1e-4 for vals in g["seed_scores_seen"].values() if len(vals) > 1
        )

        if n_official >= FLOOR_MIN_SEEDS:
            eval_tier = "FLOOR_5S"
            tier_rank = 0
            counts["verified"] += 1
        elif n_seeds >= 2:
            eval_tier = "PARTIAL"
            tier_rank = 1
            counts["single"] += 1
        elif n_seeds == 1:
            eval_tier = "SINGLE"
            tier_rank = 2
            counts["single"] += 1
        elif g["t0_pass_alias_count"] > 0:
            eval_tier = "UNSCORED"
            tier_rank = 3
            counts["unscored"] += 1
        else:
            eval_tier = "AUDIT"
            tier_rank = 4
            counts["audit"] += 1

        floor_val = round(min(active_vals), 4) if eval_tier == "FLOOR_5S" else None
        partial_worst = round(min(active_vals), 4) if n_seeds >= 2 else None
        single_best = round(max(active_vals), 4) if active_vals else None
        ipsae_mean = round(sum(active_vals) / len(active_vals), 4) if active_vals else None
        plddt_mean = round(sum(g["plddt_vals"]) / len(g["plddt_vals"]), 2) if g["plddt_vals"] else None
        avg_inf = round(sum(g["inference_secs"]) / len(g["inference_secs"]), 1) if g["inference_secs"] else None

        # Parent seq lookup for mutation diff
        parent_cid = g["parent_cid"]
        parent_seq_key = None
        parent_seq = None
        if parent_cid and parent_cid in cid_to_seq_info:
            _, p_sha, p_seq = cid_to_seq_info[parent_cid]
            parent_seq_key = p_sha[:10]
            parent_seq = p_seq
        mutations, len_delta = _compute_mutations(parent_seq, g["sequence"])

        # G3 summary across seeds
        g3_statuses = [
            str(seed_latest[s].get("assembly_status") or "NOT_EVALUATED")
            for s in active_seeds
        ]
        if any(s == "CLASH" or s == "FAIL" for s in g3_statuses):
            g3_summary = "CLASH"
        elif any(s == "PASS" for s in g3_statuses):
            g3_summary = "PASS"
        elif active_seeds:
            g3_summary = "NOT_EVALUATED"
        else:
            g3_summary = "PENDING"

        family_root = g["cluster_id"] or parent_seq_key or g["seq_key"]

        out.append({
            "seq_key": g["seq_key"],
            "seq_sha256": g["seq_sha256"],
            "target_id": g["target_id"],
            "rep_candidate_id": g["rep_candidate_id"],
            "candidate_id": g["rep_candidate_id"],  # alias for UI compatibility
            "arm_id": g["rep_arm_id"],
            "engine_mode": g["rep_engine_mode"],
            "arms": g["arms"],
            "engine_modes": g["engine_modes"],
            "cluster_id": g["cluster_id"],
            "family_root": family_root,
            "parent_cid": parent_cid,
            "parent_seq_key": parent_seq_key,
            "parent_backbone_id": g["parent_backbone_id"],
            "mutations": mutations,
            "length_delta": len_delta,
            "sequence": g["sequence"],
            "seq_len": g["seq_len"],
            "alias_count": g["alias_count"],
            "t0_pass_alias_count": g["t0_pass_alias_count"],
            "rejected_alias_count": g["rejected_alias_count"],
            "t0_pass": 1 if g["t0_pass_alias_count"] > 0 else 0,
            "rejection_reasons_list": sorted(g["rejection_reasons_set"]),
            "diagnostic_sig": g["diagnostic_sig"],
            "retention_tier": g["retention_tier"],
            "has_cif": g["has_cif"],
            "has_pae": g["has_pae"],
            "cif_relpath": g["cif_relpath"],
            "pae_u8_relpath": g["pae_u8_relpath"],
            "n_seeds": n_seeds,
            "n_official_seeds": n_official,
            "seeds_present": active_seeds,
            "eval_tier": eval_tier,
            "is_verified_floor": eval_tier == "FLOOR_5S",
            "seed_conflict": seed_conflict,
            "floor": floor_val,
            "partial_worst": partial_worst,
            "ipsae_worst": floor_val if floor_val is not None else (partial_worst if partial_worst is not None else single_best),
            "ipsae_mean": ipsae_mean,
            "ipsae_best": single_best,
            "single_best": single_best,
            "plddt_mean": plddt_mean,
            "g3_status": g3_summary,
            "max_peak_vram_mb": round(g["max_peak_vram_mb"], 1) if g["max_peak_vram_mb"] is not None else None,
            "avg_inference_sec": avg_inf,
            "first_seen": g["first_seen"],
            "last_seen": g["last_seen"],
            "last_scored_at": g["last_scored_at"],
            "_tier_rank": tier_rank,
        })

    return out, counts


def build_sequences_payload(
    store: FlywheelStore,
    target_id: str | None,
    *,
    view: str = "all",
    sort: str = "tiered",
    limit: int = 120,
    offset: int = 0,
) -> dict[str, Any]:
    """Return sequence-deduplicated candidates with tiered ranking and per-view counts."""
    items, counts = _aggregate_sequences_for_target(store, target_id)
    view_key = str(view or "all").strip().lower()

    if view_key == "verified":
        filtered = [x for x in items if x["eval_tier"] == "FLOOR_5S"]
    elif view_key == "single":
        filtered = [x for x in items if x["eval_tier"] in {"PARTIAL", "SINGLE"}]
    elif view_key == "unscored":
        filtered = [x for x in items if x["eval_tier"] == "UNSCORED"]
    elif view_key == "audit":
        filtered = [x for x in items if x["eval_tier"] == "AUDIT"]
    else:
        # "all" excludes pure T0-rejected audit noise unless view=audit
        filtered = [x for x in items if x["eval_tier"] != "AUDIT"]

    if sort == "recent":
        filtered.sort(key=lambda x: (x["last_scored_at"] or x["last_seen"] or "", x["seq_key"]), reverse=True)
    elif sort == "single_best":
        filtered.sort(
            key=lambda x: (
                -(x["single_best"] if x["single_best"] is not None else -1.0),
                x["_tier_rank"],
                x["seq_key"],
            )
        )
    else:
        filtered.sort(
            key=lambda x: (
                x["_tier_rank"],
                -(x["floor"] if x["floor"] is not None else -1.0),
                -(x["partial_worst"] if x["partial_worst"] is not None else -1.0),
                -(x["single_best"] if x["single_best"] is not None else -1.0),
                x["seq_key"],
            )
        )

    total_matched = len(filtered)
    sliced = filtered[max(0, offset) : max(0, offset) + max(1, limit)]
    for x in sliced:
        x.pop("_tier_rank", None)

    return {
        "target_id": target_id,
        "view": view_key,
        "sort": sort,
        "total_matched": total_matched,
        "counts": counts,
        "sequences": sliced,
    }


def build_sequence_detail(
    store: FlywheelStore,
    key_or_cid: str,
    *,
    target_id: str | None = None,
) -> dict[str, Any] | None:
    """Return full sequence detail: merged multi-seed predictions, all aliases, lineage, mutations, and G3."""
    raw = str(key_or_cid or "").strip()
    if not raw:
        return None

    # Resolve (target_id, seq_sha256) from either candidate_id or seq_key prefix
    cand_hit = store.query_all(
        "SELECT target_id, seq_sha256 FROM candidates WHERE candidate_id=? LIMIT 1",
        (raw,),
    )
    if cand_hit:
        tid = str(cand_hit[0]["target_id"])
        sha = str(cand_hit[0]["seq_sha256"])
    else:
        if target_id:
            sha_hit = store.query_all(
                "SELECT target_id, seq_sha256 FROM candidates WHERE target_id=? AND seq_sha256 LIKE ? LIMIT 1",
                (target_id.upper(), f"{raw}%"),
            )
        else:
            sha_hit = store.query_all(
                "SELECT target_id, seq_sha256 FROM candidates WHERE seq_sha256 LIKE ? LIMIT 1",
                (f"{raw}%",),
            )
        if not sha_hit:
            return None
        tid = str(sha_hit[0]["target_id"])
        sha = str(sha_hit[0]["seq_sha256"])

    aliases = store.query_all(
        """
        SELECT c.*, a.engine_mode
        FROM candidates c
        LEFT JOIN arms a ON a.arm_id = c.arm_id
        WHERE c.target_id=? AND c.seq_sha256=?
        ORDER BY c.created_at ASC, c.candidate_id ASC
        """,
        (tid, sha),
    )
    if not aliases:
        return None

    alias_cids = [str(a["candidate_id"]) for a in aliases]
    placeholders = ",".join("?" for _ in alias_cids)
    preds_raw = store.query_all(
        f"""
        SELECT p.prediction_id, p.candidate_id, p.protocol_digest, p.seed, p.tier,
               p.ipsae_min, p.ipsae_t_to_b, p.ipsae_b_to_t, p.ipsae_max,
               p.plddt_binder, p.plddt_complex, p.assembly_status, p.glycan_min_dist_a,
               p.clash_pairs, p.independent_delta, p.peak_vram_mb, p.inference_sec, p.created_at
        FROM predictions p
        WHERE p.candidate_id IN ({placeholders})
        ORDER BY p.seed ASC, p.created_at DESC
        """,
        tuple(alias_cids),
    )

    # Deduplicate predictions per seed (keeping latest) and flag score conflicts
    by_seed: dict[int, dict[str, Any]] = {}
    scores_by_seed: dict[int, list[float]] = {}
    for pr in preds_raw:
        s = int(pr["seed"])
        if pr.get("ipsae_min") is not None:
            scores_by_seed.setdefault(s, []).append(float(pr["ipsae_min"]))
        if s not in by_seed:
            row = dict(pr)
            row["g3_status"] = str(pr.get("assembly_status") or "NOT_EVALUATED")
            row["source_candidate_id"] = str(pr["candidate_id"])
            by_seed[s] = row

    merged_preds: list[dict[str, Any]] = []
    for s in sorted(by_seed.keys()):
        row = by_seed[s]
        vals = scores_by_seed.get(s, [])
        row["seed_conflict"] = len(vals) > 1 and (max(vals) - min(vals)) > 1e-4
        row["duplicate_eval_count"] = len(vals)
        merged_preds.append(row)

    # Choose representative alias (has_cif -> t0_pass -> L0_KEEP -> earliest)
    rep = max(
        aliases,
        key=lambda a: (
            1 if a.get("cif_relpath") else 0,
            1 if int(a.get("t0_pass") or 0) else 0,
            1 if a.get("retention_tier") == "L0_KEEP" else 0,
            -aliases.index(a),
        ),
    )
    rep_dict = dict(rep)
    try:
        rep_dict["rejection_reasons_list"] = json.loads(rep_dict.get("rejection_reasons") or "[]")
    except json.JSONDecodeError:
        rep_dict["rejection_reasons_list"] = []

    # Format aliases list
    formatted_aliases: list[dict[str, Any]] = []
    parent_cid = None
    cluster_id = None
    for a in aliases:
        try:
            rr = json.loads(a.get("rejection_reasons") or "[]")
        except json.JSONDecodeError:
            rr = []
        if not parent_cid and a.get("parent_cid"):
            parent_cid = str(a["parent_cid"])
        if not cluster_id and (a.get("cluster_id") or "").strip():
            cluster_id = str(a["cluster_id"]).strip()
        formatted_aliases.append({
            "candidate_id": str(a["candidate_id"]),
            "arm_id": str(a["arm_id"]),
            "engine_mode": normalize_engine_mode(a.get("engine_mode") or "SEED") if a.get("engine_mode") else "SEED",
            "generation_round": int(a.get("generation_round") or 0),
            "t0_pass": bool(int(a.get("t0_pass") or 0)),
            "rejection_reasons_list": rr,
            "diagnostic_sig": a.get("diagnostic_sig"),
            "retention_tier": str(a.get("retention_tier") or "AUDIT_ONLY"),
            "has_cif": bool(a.get("cif_relpath")),
            "has_pae": bool(a.get("pae_u8_relpath")),
            "created_at": str(a["created_at"]),
        })

    # Parent summary & mutations
    parent_info: dict[str, Any] | None = None
    mutations: list[str] = []
    length_delta: int | None = None
    if parent_cid:
        prows = store.query_all(
            "SELECT candidate_id, target_id, arm_id, seq_sha256, sequence, cluster_id FROM candidates WHERE candidate_id=? LIMIT 1",
            (parent_cid,),
        )
        if prows:
            pr = prows[0]
            mutations, length_delta = _compute_mutations(pr["sequence"], rep_dict["sequence"])
            p_scores = store.query_all(
                """
                SELECT p.seed, MAX(p.ipsae_min) AS score
                FROM predictions p JOIN candidates c ON p.candidate_id = c.candidate_id
                WHERE c.target_id=? AND c.seq_sha256=? AND p.ipsae_min IS NOT NULL
                GROUP BY p.seed
                """,
                (pr["target_id"], pr["seq_sha256"]),
            )
            p_off = [float(x["score"]) for x in p_scores if int(x["seed"]) in OFFICIAL_SEEDS]
            parent_info = {
                "candidate_id": str(pr["candidate_id"]),
                "seq_key": str(pr["seq_sha256"])[:10],
                "arm_id": str(pr["arm_id"]),
                "cluster_id": pr.get("cluster_id"),
                "n_seeds": len(p_off) if p_off else len(p_scores),
                "floor": round(min(p_off), 4) if len(p_off) >= FLOOR_MIN_SEEDS else None,
                "single_best": round(max(float(x["score"]) for x in p_scores), 4) if p_scores else None,
            }

    # Unique child sequences across all aliases of this sequence
    child_rows = store.query_all(
        f"""
        SELECT c.candidate_id, c.arm_id, c.seq_sha256, c.sequence, c.generation_round, c.retention_tier,
               COUNT(DISTINCT CASE WHEN p.seed IN (42,43,44,45,46) AND p.ipsae_min IS NOT NULL THEN p.seed END) AS n_official_seeds,
               COUNT(DISTINCT CASE WHEN p.ipsae_min IS NOT NULL THEN p.seed END) AS n_seeds,
               MIN(CASE WHEN p.ipsae_min IS NOT NULL THEN p.ipsae_min END) AS ipsae_worst,
               MAX(CASE WHEN p.ipsae_min IS NOT NULL THEN p.ipsae_min END) AS ipsae_best
        FROM candidates c
        LEFT JOIN predictions p ON p.candidate_id = c.candidate_id
        WHERE c.parent_cid IN ({placeholders})
        GROUP BY c.target_id, c.seq_sha256
        ORDER BY ipsae_worst DESC, c.created_at DESC
        LIMIT 50
        """,
        tuple(alias_cids),
    )
    children: list[dict[str, Any]] = []
    for ch in child_rows:
        ch_muts, ch_ld = _compute_mutations(rep_dict["sequence"], ch["sequence"])
        n_off = int(ch["n_official_seeds"] or 0)
        children.append({
            "candidate_id": str(ch["candidate_id"]),
            "seq_key": str(ch["seq_sha256"])[:10],
            "arm_id": str(ch["arm_id"]),
            "generation_round": int(ch["generation_round"] or 0),
            "retention_tier": str(ch["retention_tier"]),
            "mutations": ch_muts,
            "length_delta": ch_ld,
            "n_seeds": n_off if n_off > 0 else int(ch["n_seeds"] or 0),
            "is_verified_floor": n_off >= FLOOR_MIN_SEEDS,
            "floor": round(float(ch["ipsae_worst"]), 4) if n_off >= FLOOR_MIN_SEEDS and ch["ipsae_worst"] is not None else None,
            "single_best": round(float(ch["ipsae_best"]), 4) if ch["ipsae_best"] is not None else None,
        })

    off_vals = [float(p["ipsae_min"]) for p in merged_preds if int(p["seed"]) in OFFICIAL_SEEDS and p.get("ipsae_min") is not None]
    all_vals = [float(p["ipsae_min"]) for p in merged_preds if p.get("ipsae_min") is not None]
    n_off = len(off_vals)
    n_seeds = n_off if n_off > 0 else len(all_vals)
    if n_off >= FLOOR_MIN_SEEDS:
        eval_tier = "FLOOR_5S"
    elif n_seeds >= 2:
        eval_tier = "PARTIAL"
    elif n_seeds == 1:
        eval_tier = "SINGLE"
    elif any(a["t0_pass"] for a in formatted_aliases):
        eval_tier = "UNSCORED"
    else:
        eval_tier = "AUDIT"

    target_rows = store.query_all("SELECT * FROM targets WHERE target_id=?", (tid,))
    target = target_rows[0] if target_rows else None

    return {
        "seq_key": sha[:10],
        "seq_sha256": sha,
        "eval_tier": eval_tier,
        "is_verified_floor": eval_tier == "FLOOR_5S",
        "n_seeds": n_seeds,
        "n_official_seeds": n_off,
        "floor": round(min(off_vals), 4) if eval_tier == "FLOOR_5S" else None,
        "partial_worst": round(min(off_vals if off_vals else all_vals), 4) if n_seeds >= 2 else None,
        "single_best": round(max(off_vals if off_vals else all_vals), 4) if (off_vals or all_vals) else None,
        "cluster_id": cluster_id,
        "mutations": mutations,
        "length_delta": length_delta,
        "candidate": {
            **rep_dict,
            "cluster_id": cluster_id,
            "parent_cid": parent_cid,
            "seq_key": sha[:10],
        },
        "target": target,
        "predictions": merged_preds,
        "aliases": formatted_aliases,
        "parent": parent_info,
        "children": children,
    }


def build_telemetry_windowed(
    store: FlywheelStore,
    *,
    window: str = "24h",
    bucket: str = "auto",
    max_points: int = 180,
) -> dict[str, Any]:
    """Return windowed, bucket-downsampled telemetry snapshots (newest-first for backward compat).

    Because telemetry_snapshots record overlapping 2h rolling windows every ~30s, downsampling
    takes the LAST observation per bucket instead of summing overlapping counts.
    """
    win_key, cutoff_iso, _ = parse_window_param(window, default="24h")
    if cutoff_iso:
        raw_rows = store.query_all(
            "SELECT * FROM telemetry_snapshots WHERE window_end >= ? ORDER BY window_end ASC, snap_id ASC",
            (cutoff_iso,),
        )
    else:
        raw_rows = store.query_all(
            "SELECT * FROM telemetry_snapshots ORDER BY window_end ASC, snap_id ASC"
        )

    total_raw = len(raw_rows)
    if total_raw == 0:
        return {
            "window": win_key,
            "bucket_sec": 0,
            "total_raw": 0,
            "first_ts": None,
            "last_ts": None,
            "snapshots": [],
        }

    first_ts = str(raw_rows[0]["window_end"])
    last_ts = str(raw_rows[-1]["window_end"])

    if bucket != "auto":
        try:
            bucket_sec = max(0, int(bucket))
        except ValueError:
            bucket_sec = 0
    else:
        if total_raw <= max_points:
            bucket_sec = 0
        else:
            t0 = _parse_iso_ts(first_ts) or 0.0
            t1 = _parse_iso_ts(last_ts) or t0
            span = max(60.0, t1 - t0)
            bucket_sec = max(60, int(span / max(1, max_points)))

    if bucket_sec <= 0:
        sampled = raw_rows
    else:
        buckets: dict[int, dict[str, Any]] = {}
        order: list[int] = []
        for r in raw_rows:
            ts = _parse_iso_ts(r.get("window_end")) or 0.0
            bkey = int(ts) // bucket_sec
            if bkey not in buckets:
                order.append(bkey)
            # Last observation in bucket preserves rolling-window metrics without double-counting
            buckets[bkey] = r
        sampled = [buckets[k] for k in order]

    # Return newest-first to remain compatible with legacy callers (snapshots[0] is latest)
    sampled_desc = list(reversed(sampled))
    return {
        "window": win_key,
        "bucket_sec": bucket_sec,
        "total_raw": total_raw,
        "first_ts": first_ts,
        "last_ts": last_ts,
        "snapshots": sampled_desc,
    }


def build_progress_payload(
    store: FlywheelStore,
    *,
    window: str = "24h",
    target_id: str | None = None,
) -> dict[str, Any]:
    """Compute per-target 5-seed Floor progression staircases, window deltas, and breakthrough status."""
    win_key, cutoff_iso, now_utc = parse_window_param(window, default="24h")
    tid_filter = target_id.upper() if target_id else None

    db_sig = _db_version_signature(store.db_path)
    cache_key = (str(store.db_path), win_key, tid_filter)
    now_mono = time.monotonic()
    with _PROGRESS_CACHE_LOCK:
        hit = _PROGRESS_CACHE.get(cache_key)
        if hit and hit[1] == db_sig and (now_mono - hit[0]) < _PROGRESS_TTL_SEC:
            _PROGRESS_CACHE.move_to_end(cache_key)
            return hit[2]

    policy = load_strategy_policy(store)
    noise_band = float(policy.get("noise_band", 0.008))

    if tid_filter:
        targets = store.query_all("SELECT * FROM targets WHERE target_id=?", (tid_filter,))
    else:
        targets = store.query_all("SELECT * FROM targets ORDER BY target_id")

    arms_all = store.query_all(
        "SELECT arm_id, target_id, engine_mode, status, round_idx, best_floor_score, best_single_score, gpu_hours_spent, updated_at FROM arms"
        + (" WHERE target_id=?" if tid_filter else ""),
        (tid_filter,) if tid_filter else (),
    )
    arms_by_target: dict[str, list[dict[str, Any]]] = {}
    arm_mode_map: dict[str, str] = {}
    for a in arms_all:
        arms_by_target.setdefault(str(a["target_id"]), []).append(a)
        arm_mode_map[str(a["arm_id"])] = normalize_engine_mode(a["engine_mode"])

    # Load all non-null scored predictions joined to t0_pass candidates
    pred_rows = store.query_all(
        """
        SELECT c.target_id, c.seq_sha256, c.candidate_id, c.arm_id,
               p.seed, p.ipsae_min, p.created_at
        FROM predictions p
        JOIN candidates c ON c.candidate_id = p.candidate_id
        WHERE c.t0_pass=1 AND p.ipsae_min IS NOT NULL
        """
        + (" AND c.target_id=?" if tid_filter else "")
        + " ORDER BY p.created_at ASC, p.prediction_id ASC",
        (tid_filter,) if tid_filter else (),
    )

    # Track per-(target_id, seq_sha256) earliest completion of each official seed
    seq_state: dict[tuple[str, str], dict[str, Any]] = {}
    window_evals_by_target: dict[str, int] = {}
    window_evals_by_arm: dict[str, int] = {}
    window_unique_seqs_by_target: dict[str, set[str]] = {}

    for r in pred_rows:
        tid = str(r["target_id"])
        sha = str(r["seq_sha256"])
        ts = str(r["created_at"] or "")
        arm_id = str(r["arm_id"])
        seed = int(r["seed"])
        val = float(r["ipsae_min"])

        in_window = cutoff_iso is None or ts >= cutoff_iso
        if in_window:
            window_evals_by_target[tid] = window_evals_by_target.get(tid, 0) + 1
            window_evals_by_arm[arm_id] = window_evals_by_arm.get(arm_id, 0) + 1
            window_unique_seqs_by_target.setdefault(tid, set()).add(sha)

        skey = (tid, sha)
        st = seq_state.get(skey)
        if st is None:
            st = {
                "target_id": tid,
                "seq_sha256": sha,
                "seq_key": sha[:10],
                "candidate_id": str(r["candidate_id"]),
                "arm_id": arm_id,
                "engine_mode": arm_mode_map.get(arm_id, "SEED"),
                "official_seeds": {},  # seed -> (ts, val)
                "all_scores": [],
                "latest_ts": ts,
            }
            seq_state[skey] = st
        st["all_scores"].append(val)
        if ts > st["latest_ts"]:
            st["latest_ts"] = ts
        if seed in OFFICIAL_SEEDS:
            # Update seed score; keep earliest ts when that seed first completed, latest value
            prev = st["official_seeds"].get(seed)
            if prev is None:
                st["official_seeds"][seed] = (ts, val)
            else:
                st["official_seeds"][seed] = (prev[0], val)

    # Group 5-seed verification events by target
    verified_events_by_target: dict[str, list[dict[str, Any]]] = {}
    verified_events_by_arm: dict[str, list[dict[str, Any]]] = {}
    scatter_by_target: dict[str, list[dict[str, Any]]] = {}

    for st in seq_state.values():
        tid = st["target_id"]
        off = st["official_seeds"]
        is_5s = len(off) >= FLOOR_MIN_SEEDS
        if is_5s:
            verified_at = max(off[s][0] for s in OFFICIAL_SEEDS)
            floor_v = round(min(off[s][1] for s in OFFICIAL_SEEDS), 4)
            ev = {
                "ts": verified_at,
                "floor": floor_v,
                "seq_key": st["seq_key"],
                "candidate_id": st["candidate_id"],
                "arm_id": st["arm_id"],
                "engine_mode": st["engine_mode"],
            }
            verified_events_by_target.setdefault(tid, []).append(ev)
            verified_events_by_arm.setdefault(st["arm_id"], []).append(ev)

        if tid_filter and (cutoff_iso is None or st["latest_ts"] >= cutoff_iso):
            score_v = round(min(off[s][1] for s in OFFICIAL_SEEDS), 4) if is_5s else round(max(st["all_scores"]), 4)
            scatter_by_target.setdefault(tid, []).append({
                "ts": max(off[s][0] for s in OFFICIAL_SEEDS) if is_5s else st["latest_ts"],
                "score": score_v,
                "n_seeds": len(off) if off else len(st["all_scores"]),
                "is_floor": is_5s,
                "engine_mode": st["engine_mode"],
                "arm_id": st["arm_id"],
                "seq_key": st["seq_key"],
                "candidate_id": st["candidate_id"],
            })

    now_ts = now_utc.timestamp()
    target_results: list[dict[str, Any]] = []
    for t in targets:
        tid = str(t["target_id"])
        ctrl = float(t["ctrl_ipsae_min"]) if t.get("ctrl_ipsae_min") is not None else None
        t_arms = arms_by_target.get(tid, [])
        active_arms = sum(1 for a in t_arms if str(a["status"]).upper() == "ACTIVE")
        evs = sorted(verified_events_by_target.get(tid, []), key=lambda e: (e["ts"], e["seq_key"]))

        staircase: list[dict[str, Any]] = []
        best_so_far: float | None = None
        baseline_at_start: float | None = None
        new_verified_in_window = 0
        last_improvement_at: str | None = None

        for ev in evs:
            if cutoff_iso and ev["ts"] < cutoff_iso:
                if baseline_at_start is None or ev["floor"] > baseline_at_start:
                    baseline_at_start = ev["floor"]
            else:
                new_verified_in_window += 1

            if best_so_far is None or ev["floor"] > best_so_far + 1e-6:
                best_so_far = ev["floor"]
                last_improvement_at = ev["ts"]
                staircase.append({
                    "ts": ev["ts"],
                    "floor": best_so_far,
                    "seq_key": ev["seq_key"],
                    "candidate_id": ev["candidate_id"],
                    "arm_id": ev["arm_id"],
                    "engine_mode": ev["engine_mode"],
                })

        # Window-scoped staircase slice (including window-start baseline point for smooth sparkline)
        window_staircase: list[dict[str, Any]] = []
        if cutoff_iso and baseline_at_start is not None:
            window_staircase.append({"ts": cutoff_iso, "floor": baseline_at_start, "seq_key": None, "baseline": True})
        for pt in staircase:
            if cutoff_iso is None or pt["ts"] >= cutoff_iso:
                window_staircase.append(pt)
        if best_so_far is not None and (not window_staircase or window_staircase[-1]["ts"] != now_utc.isoformat()):
            window_staircase.append({"ts": now_utc.isoformat(), "floor": best_so_far, "seq_key": staircase[-1]["seq_key"] if staircase else None, "terminal": True})

        if best_so_far is not None and baseline_at_start is not None:
            delta = round(best_so_far - baseline_at_start, 4)
        elif best_so_far is not None and cutoff_iso is None and staircase:
            delta = round(best_so_far - staircase[0]["floor"], 4)
        else:
            delta = None

        win_evals = window_evals_by_target.get(tid, 0)
        new_uniq = len(window_unique_seqs_by_target.get(tid, set()))
        imp_ts = _parse_iso_ts(last_improvement_at)
        hours_since_imp = round((now_ts - imp_ts) / 3600.0, 1) if imp_ts is not None else None

        # Status classification (computed authoritatively on backend)
        if delta is not None and delta > noise_band:
            status = "BREAKTHROUGH"
        elif best_so_far is not None and baseline_at_start is None and new_verified_in_window > 0:
            status = "BREAKTHROUGH"
        elif delta is not None and delta > 1e-6:
            status = "CLIMBING"
        elif active_arms == 0:
            status = "DORMANT"
        elif win_evals == 0 or (hours_since_imp is not None and hours_since_imp >= 24.0):
            status = "STALLED"
        else:
            status = "PLATEAU"

        entry: dict[str, Any] = {
            "target_id": tid,
            "molecule_type": str(t["molecule_type"]),
            "ctrl_ipsae_min": round(ctrl, 4) if ctrl is not None else None,
            "best_floor_now": best_so_far,
            "best_floor_at_window_start": baseline_at_start,
            "delta": delta,
            "noise_band": noise_band,
            "status": status,
            "last_improvement_at": last_improvement_at,
            "hours_since_improvement": hours_since_imp,
            "active_arms": active_arms,
            "window_evals": win_evals,
            "new_verified_5seed": new_verified_in_window,
            "new_unique_seqs": new_uniq,
            "staircase": staircase,
            "window_staircase": window_staircase,
        }

        if tid_filter:
            sc = sorted(scatter_by_target.get(tid, []), key=lambda x: x["ts"])
            if len(sc) > 400:
                sc = sc[-400:]
            entry["scatter_points"] = sc

            # Arm efficiency leaderboard
            arm_board: list[dict[str, Any]] = []
            for a in t_arms:
                aid = str(a["arm_id"])
                a_evs = sorted(verified_events_by_arm.get(aid, []), key=lambda e: e["ts"])
                a_before: float | None = None
                a_now: float | None = None
                a_last_imp: str | None = None
                for ev in a_evs:
                    if cutoff_iso and ev["ts"] < cutoff_iso:
                        a_before = ev["floor"] if a_before is None else max(a_before, ev["floor"])
                    if a_now is None or ev["floor"] > a_now + 1e-6:
                        a_now = ev["floor"]
                        a_last_imp = ev["ts"]
                a_delta = round(a_now - a_before, 4) if (a_now is not None and a_before is not None) else (
                    round(a_now - (ctrl or 0.0), 4) if (a_now is not None and cutoff_iso is None) else None
                )
                gpuh = float(a.get("gpu_hours_spent") or 0.0)
                gain_base = max(0.0, (a_now - (ctrl or 0.0))) if a_now is not None else 0.0
                arm_board.append({
                    "arm_id": aid,
                    "engine_mode": normalize_engine_mode(a["engine_mode"]),
                    "status": str(a["status"]),
                    "round_idx": int(a.get("round_idx") or 0),
                    "best_floor": a_now if a_now is not None else a.get("best_floor_score"),
                    "best_single": a.get("best_single_score"),
                    "delta_floor_window": a_delta,
                    "last_improvement_at": a_last_imp,
                    "gpu_hours": round(gpuh, 3),
                    "floor_gain_per_gpu_h": round(gain_base / max(0.1, gpuh), 4) if a_now is not None else None,
                    "window_evals": window_evals_by_arm.get(aid, 0),
                })
            arm_board.sort(
                key=lambda x: (
                    0 if x["status"] == "ACTIVE" else 1,
                    -(x["best_floor"] if x["best_floor"] is not None else -1.0),
                    -(x["floor_gain_per_gpu_h"] if x["floor_gain_per_gpu_h"] is not None else -1.0),
                    x["arm_id"],
                )
            )
            entry["arm_leaderboard"] = arm_board

        target_results.append(entry)

    target_results.sort(
        key=lambda x: (
            -(x["best_floor_now"] if x["best_floor_now"] is not None else -1.0),
            x["target_id"],
        )
    )

    # Window summary KPIs
    total_win_evals = sum(t["window_evals"] for t in target_results)
    total_new_5s = sum(t["new_verified_5seed"] for t in target_results)
    total_new_uniq = sum(t["new_unique_seqs"] for t in target_results)
    breakthrough_targets = [t["target_id"] for t in target_results if t["status"] == "BREAKTHROUGH"]
    stalled_targets = [t["target_id"] for t in target_results if t["status"] == "STALLED"]

    payload = {
        "window": win_key,
        "cutoff_at": cutoff_iso,
        "generated_at": now_utc.isoformat(),
        "noise_band": noise_band,
        "summary": {
            "window_evals": total_win_evals,
            "new_verified_5seed": total_new_5s,
            "new_unique_seqs": total_new_uniq,
            "breakthrough_targets": breakthrough_targets,
            "stalled_targets": stalled_targets,
        },
        "targets": target_results,
    }
    with _PROGRESS_CACHE_LOCK:
        _PROGRESS_CACHE[cache_key] = (now_mono, db_sig, payload)
        _PROGRESS_CACHE.move_to_end(cache_key)
        stale_keys = [k for k, v in _PROGRESS_CACHE.items() if (now_mono - v[0]) >= _PROGRESS_TTL_SEC]
        for k in stale_keys:
            _PROGRESS_CACHE.pop(k, None)
        while len(_PROGRESS_CACHE) > _PROGRESS_CACHE_MAX_ENTRIES:
            _PROGRESS_CACHE.popitem(last=False)
    return payload


def build_changes_payload(
    store: FlywheelStore,
    mem: MemoryStore,
    *,
    window: str = "24h",
    limit: int = 40,
) -> dict[str, Any]:
    """Merge recent breakthroughs, RSI events, Horon reviews, and Director runs into one chronological feed."""
    win_key, cutoff_iso, now_utc = parse_window_param(window, default="24h")
    events: list[dict[str, Any]] = []

    # 1. 5-seed Floor breakthroughs from progress staircase
    prog = build_progress_payload(store, window=win_key)
    for t in prog["targets"]:
        tid = t["target_id"]
        prev_floor = t.get("best_floor_at_window_start")
        for pt in t["staircase"]:
            if cutoff_iso and pt["ts"] < cutoff_iso:
                prev_floor = pt["floor"]
                continue
            delta_s = f" (+{pt['floor'] - prev_floor:.4f})" if prev_floor is not None else ""
            events.append({
                "id": f"champ:{tid}:{pt['seq_key']}:{pt['ts']}",
                "occurred_at": pt["ts"],
                "kind": "BREAKTHROUGH",
                "source": "flywheel",
                "target_id": tid,
                "seq_key": pt.get("seq_key"),
                "title": f"{tid} 5-seed Floor 刷新 {pt['floor']:.4f}{delta_s}",
                "detail": f"序列 {pt.get('seq_key')} · 臂 {pt.get('arm_id')} ({pt.get('engine_mode')})",
            })
            prev_floor = pt["floor"]

    # 2. RSI events
    rsi_rows = store.query_all(
        "SELECT * FROM rsi_events"
        + (" WHERE created_at >= ?" if cutoff_iso else "")
        + " ORDER BY created_at DESC, event_id DESC LIMIT ?",
        (cutoff_iso, limit) if cutoff_iso else (limit,),
    )
    for r in rsi_rows:
        events.append({
            "id": f"rsi:{r['event_id']}",
            "occurred_at": str(r["created_at"]),
            "kind": "RSI_EVENT",
            "source": "flywheel",
            "target_id": r.get("target_id"),
            "title": f"[{r['layer']}] {r['trigger_metric']} · {r['verification_status']}",
            "detail": str(r.get("after_json") or "")[:160],
        })

    # 3. Director runs
    dir_rows = store.query_all(
        "SELECT run_id, status, trigger_reason, conclusion, tokens_total, started_at, finished_at FROM director_runs"
        + (" WHERE started_at >= ?" if cutoff_iso else "")
        + " ORDER BY started_at DESC LIMIT ?",
        (cutoff_iso, min(limit, 25)) if cutoff_iso else (min(limit, 25),),
    )
    for d in dir_rows:
        ts = str(d.get("finished_at") or d.get("started_at") or "")
        events.append({
            "id": f"dir:{d['run_id']}",
            "occurred_at": ts,
            "kind": "DIRECTOR_RUN",
            "source": "flywheel",
            "target_id": None,
            "title": f"Director 巡检 ({d['status']} · {d['trigger_reason']})",
            "detail": (str(d.get("conclusion") or "")[:160] or f"Token {int(d.get('tokens_total') or 0):,}"),
        })

    # 4. Horon review snapshots (created or resolved in window)
    try:
        rev_rows = mem.list_reviews(status="all", limit=min(limit, 40))
    except Exception:
        rev_rows = []
    for rv in rev_rows:
        ts = str(rv.get("resolved_at") or rv.get("created_at") or "")
        if cutoff_iso and ts < cutoff_iso:
            continue
        events.append({
            "id": f"rev:{rv['id']}:{rv.get('status')}",
            "occurred_at": ts,
            "kind": "REVIEW",
            "source": "memory",
            "target_id": None,
            "title": f"Horon 审阅 #{rv['id']} [{rv.get('status')}] · {rv.get('title')}",
            "detail": str(rv.get("rationale") or "")[:160],
        })

    events.sort(key=lambda e: (e["occurred_at"], e["source"], e["id"]), reverse=True)
    return {
        "window": win_key,
        "generated_at": now_utc.isoformat(),
        "events": events[: max(1, int(limit))],
    }

"""Deterministic sequence-family clustering and safe idempotent backfill for flywheel candidates.

Design goals:
- Preserve all existing non-empty catalog cluster_id labels.
- Guarantee exact (target_id, seq_sha256) aliases always share one cluster_id.
- Guarantee point-polish / local-CDR children inherit their parent's cluster_id so 1..6 aa
  mutations never fracture into fake diversity clusters.
- For VHH targets, compare variable CDR regions (skipping conserved FR1/FR2/FR3/FR4 framework)
  so a shared VHH framework does not collapse distinct CDR families into one cluster.
- Compute sequence comparisons completely outside SQLite write transactions, committing
  backfills in short batched transactions to avoid blocking the worker or dashboard.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from src.science.gate.selection import edit_similarity

_FAMILY_NUM_RE = re.compile(r"-F(\d+)$")


def extract_cluster_region(
    sequence: str,
    molecule_type: str,
    *,
    cdr1: str | None = None,
    cdr2: str | None = None,
    cdr3: str | None = None,
) -> str:
    """Return the sequence region used for family identity comparison."""
    seq = str(sequence or "").strip().upper()
    if str(molecule_type or "").upper() != "VHH":
        return seq
    explicit = [str(c).strip().upper() for c in (cdr1, cdr2, cdr3) if c and str(c).strip()]
    if explicit:
        return "|".join(explicit)
    # Approximate IMGT VHH variable loops when explicit ANARCII CDR annotations are absent:
    # FR1 ~1..25, CDR1 ~26..36, FR2 ~37..48, CDR2 ~49..65, FR3 ~66..94, CDR3 ~95..len-11, FR4 ~last 11 aa.
    n = len(seq)
    if n < 95:
        return seq
    c1 = seq[25:36]
    c2 = seq[48:65]
    c3_end = max(95, n - 11)
    c3 = seq[94:c3_end]
    return f"{c1}|{c2}|{c3}"


def _fast_region_similarity(left: str, right: str, threshold: float) -> float:
    """Upper-bound prefiltered similarity using edit_similarity (exact for equal-length near-matches)."""
    if left == right:
        return 1.0
    n1, n2 = len(left), len(right)
    if n1 == 0 or n2 == 0:
        return 0.0
    max_len = max(n1, n2)
    # Length difference alone gives a strict upper bound on 1 - edit_distance / max_len.
    if 1.0 - abs(n1 - n2) / max_len < threshold:
        return 0.0
    if n1 == n2:
        # Hamming similarity is a fast lower bound; if already >= threshold no DP needed.
        matches = sum(1 for a, b in zip(left, right) if a == b)
        ham = matches / n1
        if ham >= threshold:
            return ham
    return edit_similarity(left, right)


def _next_family_index(existing_clusters: set[str], target_id: str) -> int:
    prefix = f"{target_id}-F"
    hi = 0
    for cid in existing_clusters:
        if cid.startswith(prefix):
            m = _FAMILY_NUM_RE.search(cid)
            if m:
                hi = max(hi, int(m.group(1)))
    return hi + 1


def resolve_cluster_id(
    store: Any,
    target_id: str,
    sequence: str,
    *,
    molecule_type: str = "VHH",
    parent_cid: str | None = None,
    existing_cluster_id: str | None = None,
    cdr1: str | None = None,
    cdr2: str | None = None,
    cdr3: str | None = None,
    vhh_cdr_threshold: float = 0.70,
    full_seq_threshold: float = 0.75,
) -> str:
    """Resolve a deterministic cluster_id for a single candidate outside any write transaction."""
    if existing_cluster_id and str(existing_cluster_id).strip():
        return str(existing_cluster_id).strip()

    tid = str(target_id).strip().upper()
    seq = str(sequence or "").strip().upper()
    seq_sha = hashlib.sha256(seq.encode()).hexdigest()

    # 1. Exact (target_id, seq_sha256) match
    exact = store.query_all(
        "SELECT cluster_id FROM candidates WHERE target_id=? AND seq_sha256=? "
        "AND cluster_id IS NOT NULL AND cluster_id != '' LIMIT 1",
        (tid, seq_sha),
    )
    if exact:
        return str(exact[0]["cluster_id"])

    # 2. Walk parent lineage (cycle-safe, max 12 hops)
    cur_parent = str(parent_cid).strip() if parent_cid else ""
    seen_parents: set[str] = set()
    hops = 0
    while cur_parent and cur_parent not in seen_parents and hops < 12:
        seen_parents.add(cur_parent)
        hops += 1
        prows = store.query_all(
            "SELECT cluster_id, parent_cid FROM candidates WHERE candidate_id=? LIMIT 1",
            (cur_parent,),
        )
        if not prows:
            break
        pcl = str(prows[0].get("cluster_id") or "").strip()
        if pcl:
            return pcl
        cur_parent = str(prows[0].get("parent_cid") or "").strip()

    # 3. Compare against existing cluster representatives for this target
    reps = store.query_all(
        """
        SELECT cluster_id, sequence, cdr1, cdr2, cdr3
        FROM candidates
        WHERE target_id=? AND cluster_id IS NOT NULL AND cluster_id != ''
        GROUP BY cluster_id
        ORDER BY MIN(created_at) ASC, candidate_id ASC
        """,
        (tid,),
    )
    region = extract_cluster_region(seq, molecule_type, cdr1=cdr1, cdr2=cdr2, cdr3=cdr3)
    threshold = float(vhh_cdr_threshold if str(molecule_type).upper() == "VHH" else full_seq_threshold)

    best_cl: str | None = None
    best_sim = -1.0
    existing_names: set[str] = set()
    for r in reps:
        cl = str(r["cluster_id"]).strip()
        existing_names.add(cl)
        rep_reg = extract_cluster_region(
            str(r["sequence"] or ""),
            molecule_type,
            cdr1=r.get("cdr1"),
            cdr2=r.get("cdr2"),
            cdr3=r.get("cdr3"),
        )
        sim = _fast_region_similarity(region, rep_reg, threshold)
        if sim >= threshold and sim > best_sim:
            best_sim = sim
            best_cl = cl

    if best_cl is not None:
        return best_cl

    next_idx = _next_family_index(existing_names, tid)
    return f"{tid}-F{next_idx:03d}"


def backfill_missing_cluster_ids(
    store: Any,
    *,
    batch_size: int = 200,
    vhh_cdr_threshold: float = 0.70,
    full_seq_threshold: float = 0.75,
) -> dict[str, Any]:
    """Idempotently backfill NULL/empty cluster_id rows without overwriting existing labels.

    All similarity computation runs in memory on a single read snapshot outside SQLite write
    locks; database updates commit in short batched transactions.
    """
    target_mtypes = {
        str(r["target_id"]): str(r["molecule_type"] or "VHH").upper()
        for r in store.query_all("SELECT target_id, molecule_type FROM targets")
    }
    rows = store.query_all(
        """
        SELECT candidate_id, target_id, parent_cid, cluster_id, seq_sha256,
               sequence, cdr1, cdr2, cdr3, created_at
        FROM candidates
        ORDER BY created_at ASC, candidate_id ASC
        """
    )

    total_rows = len(rows)
    cid_to_row: dict[str, dict[str, Any]] = {}
    cid_to_cluster: dict[str, str] = {}
    seq_to_cluster: dict[tuple[str, str], str] = {}
    already_clustered = 0

    for r in rows:
        cid = str(r["candidate_id"])
        tid = str(r["target_id"])
        sha = str(r["seq_sha256"])
        cid_to_row[cid] = r
        cl = str(r.get("cluster_id") or "").strip()
        if cl:
            already_clustered += 1
            cid_to_cluster[cid] = cl
            seq_to_cluster.setdefault((tid, sha), cl)

    # Phase A: propagate exact (target_id, seq_sha256) matches and parent_cid ancestry chains
    changed = True
    while changed:
        changed = False
        for r in rows:
            cid = str(r["candidate_id"])
            if cid in cid_to_cluster:
                continue
            tid = str(r["target_id"])
            sha = str(r["seq_sha256"])
            hit = seq_to_cluster.get((tid, sha))
            if not hit:
                cur_p = str(r.get("parent_cid") or "").strip()
                visited: set[str] = set()
                while cur_p and cur_p not in visited:
                    visited.add(cur_p)
                    if cur_p in cid_to_cluster:
                        hit = cid_to_cluster[cur_p]
                        break
                    prow = cid_to_row.get(cur_p)
                    if not prow:
                        break
                    hit = seq_to_cluster.get((str(prow["target_id"]), str(prow["seq_sha256"])))
                    if hit:
                        break
                    cur_p = str(prow.get("parent_cid") or "").strip()
            if hit:
                cid_to_cluster[cid] = hit
                seq_to_cluster.setdefault((tid, sha), hit)
                changed = True

    # Phase B: build per-target cluster representatives from already-resolved items
    reps_by_target: dict[str, list[tuple[str, str]]] = {}
    seen_clusters_by_target: dict[str, set[str]] = {}
    for r in rows:
        cid = str(r["candidate_id"])
        cl = cid_to_cluster.get(cid)
        if not cl:
            continue
        tid = str(r["target_id"])
        seen_set = seen_clusters_by_target.setdefault(tid, set())
        if cl in seen_set:
            continue
        seen_set.add(cl)
        mtype = target_mtypes.get(tid, "VHH")
        reg = extract_cluster_region(
            str(r["sequence"] or ""),
            mtype,
            cdr1=r.get("cdr1"),
            cdr2=r.get("cdr2"),
            cdr3=r.get("cdr3"),
        )
        reps_by_target.setdefault(tid, []).append((cl, reg))

    # Phase C: greedily cluster remaining unique (target_id, seq_sha256) in chronological order
    next_idx_by_target: dict[str, int] = {
        tid: _next_family_index(cl_set, tid) for tid, cl_set in seen_clusters_by_target.items()
    }
    updates: list[tuple[str, str]] = []
    for r in rows:
        cid = str(r["candidate_id"])
        if str(r.get("cluster_id") or "").strip():
            continue
        tid = str(r["target_id"])
        sha = str(r["seq_sha256"])
        cl = cid_to_cluster.get(cid) or seq_to_cluster.get((tid, sha))
        if not cl:
            mtype = target_mtypes.get(tid, "VHH")
            threshold = float(vhh_cdr_threshold if mtype == "VHH" else full_seq_threshold)
            reg = extract_cluster_region(
                str(r["sequence"] or ""),
                mtype,
                cdr1=r.get("cdr1"),
                cdr2=r.get("cdr2"),
                cdr3=r.get("cdr3"),
            )
            best_cl: str | None = None
            best_sim = -1.0
            for rep_cl, rep_reg in reps_by_target.get(tid, []):
                sim = _fast_region_similarity(reg, rep_reg, threshold)
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_cl = rep_cl
            if best_cl is not None:
                cl = best_cl
            else:
                idx = next_idx_by_target.get(tid, 1)
                cl = f"{tid}-F{idx:03d}"
                next_idx_by_target[tid] = idx + 1
                seen_clusters_by_target.setdefault(tid, set()).add(cl)
                reps_by_target.setdefault(tid, []).append((cl, reg))
            seq_to_cluster[(tid, sha)] = cl
        cid_to_cluster[cid] = cl
        updates.append((cl, cid))

    # Phase D: commit in short batched transactions, filling ONLY NULL/empty rows
    written = 0
    step = max(1, int(batch_size))
    for i in range(0, len(updates), step):
        chunk = updates[i : i + step]
        with store.transaction() as db:
            cur = db.executemany(
                "UPDATE candidates SET cluster_id=? WHERE candidate_id=? AND (cluster_id IS NULL OR cluster_id = '')",
                chunk,
            )
            written += cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

    return {
        "total_rows": total_rows,
        "already_clustered": already_clustered,
        "backfilled_rows": written,
        "unique_clusters_by_target": {
            tid: len(cl_set) for tid, cl_set in sorted(seen_clusters_by_target.items())
        },
    }

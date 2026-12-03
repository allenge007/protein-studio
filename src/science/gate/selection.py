"""Deterministic lineage pruning and diversity selection, without deleting candidates."""
from collections import defaultdict
import math


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def effective_rank_score(row, policy=None):
    """Rank score incorporating multi-seed stability and high-score auxiliary packing when present."""
    base = row.get("contest_score")
    if not finite(base):
        return None
    base = float(base)
    ranking = (policy or {}).get("ranking") or {}
    seed_count = row.get("t2_seed_count") or 0
    mean_val = row.get("t2_ipsae_mean")
    med_val = row.get("t2_ipsae_median")
    std_val = row.get("t2_ipsae_std")
    if seed_count >= 3 and finite(mean_val) and finite(med_val):
        std_penalty = float(ranking.get("stability_std_penalty", 0.15))
        std_term = float(std_val) if finite(std_val) else 0.0
        base = 0.5 * float(med_val) + 0.5 * float(mean_val) - std_penalty * std_term
    aux_cfg = ranking.get("high_score_aux_ranking") or {}
    min_score = float(aux_cfg.get("min_contest_score", 0.45))
    aux_weight = float(aux_cfg.get("aux_packing_weight", 0.02))
    aux_val = row.get("aux_packing_score")
    if aux_cfg.get("enabled", True) and float(row["contest_score"]) >= min_score and finite(aux_val):
        return float(base + aux_weight * float(aux_val))
    return float(base)


def score_order(row, policy=None):
    rank_val = effective_rank_score(row, policy)
    score = rank_val if rank_val is not None else -float("inf")
    return (-score, row.get("display_id", ""), row["candidate_id"])


def cluster_heads(rows, limit=2, policy=None):
    groups, ranks = defaultdict(list), {}
    for row in rows:
        if row.get("t0_pass") and row.get("gate_status") != "FAIL" and finite(row.get("contest_score")) and not row.get("t2_rejection_reasons"):
            groups[(row["epitope_id"], row["parent_backbone_id"])].append(row)
    heads = []
    for group in groups.values():
        for rank, row in enumerate(sorted(group, key=lambda r: score_order(r, policy)), 1):
            ranks[row["candidate_id"]] = rank
            if rank <= limit:
                heads.append(row)
    return sorted(heads, key=lambda r: score_order(r, policy)), ranks


def sequence_key(row):
    spans = row.get("official_cdr_spans")
    if row.get("molecule_type") == "VHH" and spans and row.get("official_cdr_numbering") == "anarcii_imgt":
        return "cdr", "|".join(row["sequence"][start-1:end] for start,end in spans)
    return "full_sequence", row.get("sequence") or row["candidate_id"]


def annotate_sequence_diversity(rows):
    """Exact CDR/full-sequence families only; no uncalibrated similarity rejection."""
    families, previous = {}, []
    for row in sorted(rows, key=lambda r: (-r.get("contest_score",0) if finite(r.get("contest_score")) else 0, r["candidate_id"])):
        scope, sequence = sequence_key(row)
        key = (scope, sequence)
        head = families.setdefault(key, row["candidate_id"])
        row["sequence_diversity"] = {"scope":scope,"representative_id":head,
                                     "exact_repeat":head != row["candidate_id"]}
        def nearest(items, sequence):
            if not items:return None
            compared=[(edit_similarity(sequence,other),cid) for cid,other in items]
            similarity,cid=max(compared,key=lambda item:(item[0],item[1]))
            return {"candidate_id":cid,"similarity":similarity,"method":"1-normalized_levenshtein_distance"}
        row["sequence_diversity"]["nearest_full_sequence"]=nearest([(r["candidate_id"],r["sequence"]) for r in previous],row["sequence"])
        row["sequence_diversity"]["nearest_cdr"]=nearest([(r["candidate_id"],sequence_key(r)[1]) for r in previous if sequence_key(r)[0]=="cdr"],sequence) if scope=="cdr" else None
        previous.append(row)


def edit_similarity(left,right):
    if not left and not right:return 1.0
    costs=list(range(len(right)+1))
    for i,a in enumerate(left,1):
        updated=[i]
        for j,b in enumerate(right,1):
            updated.append(min(updated[-1]+1,costs[j]+1,costs[j-1]+(a!=b)))
        costs=updated
    return 1-costs[-1]/max(len(left),len(right))


def diverse_order(rows, *, prefer_distinct_sequences=False, policy=None):
    """One best backbone per epitope first, then unseen backbones, then remaining heads."""
    remaining = sorted(rows, key=lambda r: score_order(r, policy))
    ordered, epitopes, backbones, sequences = [], set(), set(), set()
    while remaining:
        row = next((r for r in remaining if r["epitope_id"] not in epitopes), None)
        if row is None:
            row = next((r for r in remaining if (r["epitope_id"], r["parent_backbone_id"]) not in backbones), remaining[0])
        if prefer_distinct_sequences and sequence_key(row) in sequences:
            row = next((r for r in remaining if sequence_key(r) not in sequences), row)
        remaining.remove(row)
        ordered.append(row)
        epitopes.add(row["epitope_id"])
        backbones.add((row["epitope_id"], row["parent_backbone_id"]))
        sequences.add(sequence_key(row))
    return ordered


def review_plan(rows, policy, budget, already_crosschecked=(), campaign=None):
    if campaign:
        from .submit_gate import evaluate_gates
        rows = [{**r, **evaluate_gates(r, campaign)} for r in rows]
    tiers = policy["funnel_tiers"]
    heads, ranks = cluster_heads(rows, tiers["tier_2_contest_review"]["max_representatives_per_cluster"])
    finalists = diverse_order(heads)[:policy["ranking"]["max_export"]]
    cross = tiers["tier_3_crosscheck"]
    quota = min(math.ceil(len(finalists) * cross["max_fraction_of_finalists"]),
                budget.get("max_crosschecks", cross["canary_max_per_target"]))
    remaining = max(0, quota - len(set(already_crosschecked)))
    min_cs = cross.get("min_contest_score")
    eligible_cross = [r for r in finalists if r["candidate_id"] not in already_crosschecked]
    if min_cs is not None:
        eligible_cross = [
            r for r in eligible_cross
            if isinstance(r.get("contest_score"), (int, float))
            and not isinstance(r.get("contest_score"), bool)
            and math.isfinite(r["contest_score"])
            and float(r["contest_score"]) >= float(min_cs)
        ]
    choices = eligible_cross[:remaining]
    return {"t2_cluster_ranks": ranks, "head_ids": [r["candidate_id"] for r in heads],
            "finalist_ids": [r["candidate_id"] for r in finalists],
            "crosscheck_ids": [r["candidate_id"] for r in choices],
            "crosscheck_reason": "Single-seed independent review of high-ranked, epitope/backbone-diverse representatives",
            "selection_policy": "Campaign score within clusters; epitope and backbone coverage before additional representatives"}

"""SAG2 two-hop situational recall over Horon concepts (JEV Decisions API default + BM25 fallback)."""
from __future__ import annotations

from contextlib import closing
import re
from typing import Any

from .jev import JevConfig, JevUnavailableError, score_candidates
from .store import MemoryStore, cjk_augmented_tokens


def _lexical_score(query: str, name: str, when_to_read: str, content: str, tags: list[str]) -> float:
    q = query.strip().casefold()
    if not q:
        return 0.0
    hay_title = f"{name} {' '.join(tags)}".casefold()
    hay_all = f"{hay_title} {when_to_read} {content}".casefold()

    tokens = [t for t in re.split(r"[\s,，。；;、/]+", q) if t]
    for run in re.findall(r"[\u4e00-\u9fff]+", q):
        if len(run) >= 2:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
        else:
            tokens.append(run)
    uniq = set(tokens) or {q}
    hits = 0.0
    for tok in uniq:
        if tok in hay_title:
            hits += 1.5
        elif tok in hay_all:
            hits += 1.0
    return min(1.0, hits / max(1.0, len(uniq) * 1.2))


def _fts_rank_map(store: MemoryStore, query: str, limit: int = 40) -> dict[int, float]:
    toks = [t for t in cjk_augmented_tokens(query).split() if len(t) >= 2][:24]
    if not toks:
        return {}
    match_expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)
    try:
        with closing(store._connect()) as db:
            rows = db.execute(
                """
                SELECT concept_id, bm25(concepts_fts) AS rank
                FROM concepts_fts
                WHERE concepts_fts MATCH ?
                ORDER BY rank ASC LIMIT ?
                """,
                (match_expr, int(limit)),
            ).fetchall()
        out: dict[int, float] = {}
        for idx, r in enumerate(rows):
            out[int(r["concept_id"])] = round(1.0 / (1.0 + 0.15 * idx), 4)
        return out
    except Exception:
        return {}


def _extract_expansion_terms(text: str) -> list[str]:
    """Extract high-signal domain terms (targets, engines, failure signatures) for SAG2 Hop-2 expansion."""
    hits = re.findall(
        r"\b(?:EGFR|TNFA|GLP1R|TFR1|TL1A|TNFR1|IL7RA|RFD4|MPNN|ESMFold2|PARTIAL_DIFFUSION|LOCAL_CDR_EVOLVE|"
        r"NO_CONTACT|CLASH_LOW_CONF|UNFOLDED_DOMAIN|INTERFACE_SLIP|SEED_SPIKE|OOM|offload|ipSAE|glycan|CDR3)\b",
        str(text or ""),
        flags=re.IGNORECASE,
    )
    return list(dict.fromkeys(h.upper() for h in hits))


def recall_sag2(
    store: MemoryStore,
    query: str,
    *,
    tag: str | None = None,
    target_id: str | None = None,
    limit: int = 8,
    offline: bool = False,
    jev_cfg: JevConfig | None = None,
    scorer_fn: Any | None = None,
) -> dict[str, Any]:
    """Two-hop SAG2 situational recall: FTS5/BM25 prefilter -> JEV Decisions API (default) -> Horon hop-2."""
    concepts = store.list_concepts(status="active", tag=tag, target_id=target_id, limit=500)
    if not concepts:
        return {
            "query": query,
            "engine": "empty",
            "model": None,
            "fallback_reason": "Memory database has no active concepts yet.",
            "hops": 0,
            "hits": [],
        }

    fts_scores = _fts_rank_map(store, query, limit=60)
    by_id: dict[int, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    for c in concepts:
        cid = int(c["id"])
        lex = _lexical_score(query, c["name"], c["when_to_read"], c["content"], c["tags"])
        fts_b = fts_scores.get(cid, 0.0)
        pre = round(0.70 * lex + 0.30 * fts_b, 4)
        rec = {**c, "pre_score": pre, "lex_score": round(lex, 4)}
        by_id[cid] = rec
        records.append(rec)

    cfg = jev_cfg or JevConfig()
    max_hop1 = max(10, int(cfg.max_hop1_candidates))
    if len(records) <= 60:
        hop1_pool = records
    else:
        hop1_pool = sorted(records, key=lambda r: (-r["pre_score"], -int(r["help_count"]), int(r["id"])))[:max_hop1]

    engine = "bm25_fallback"
    model_used: str | None = None
    fallback_reason: str | None = "offline flag set" if offline else None
    hop1_scores: dict[int, float] = {}
    hop2_scores: dict[int, float] = {}
    hops_used = 1

    active_scorer = scorer_fn or score_candidates

    if not offline and cfg.enabled:
        payload_cands = [
            {
                "id": str(r["id"]),
                "title": r["name"],
                "text": r["when_to_read"] or r["content"][:280],
            }
            for r in hop1_pool
        ]
        try:
            ranked = active_scorer(query, payload_cands, cfg)
            hop1_scores = {int(item["id"]): float(item["score"]) for item in ranked}
            engine = "jev"
            model_used = cfg.model
            fallback_reason = None
        except JevUnavailableError as exc:
            fallback_reason = str(exc)

    if engine != "jev":
        hop1_scores = {int(r["id"]): float(r["pre_score"]) for r in hop1_pool if r["pre_score"] > 0.0}

    # Hop 2: SAG2 multi-hop expansion via Horon co-reading edges + extracted seed domain terms
    seed_ids = [
        cid for cid, sc in sorted(hop1_scores.items(), key=lambda x: -x[1])
        if sc >= (cfg.hop2_seed_threshold if engine == "jev" else 0.25)
    ][:5]

    hop2_candidates: dict[int, float] = {}
    if seed_ids:
        # 2a. Expand along Horon concept_transitions
        for sid in seed_ids:
            seed_sc = hop1_scores.get(sid, 0.5)
            for nb in by_id.get(sid, {}).get("suggested_next") or ():
                nid = int(nb["id"])
                if nid in by_id and nid not in hop1_scores:
                    hop2_candidates[nid] = max(hop2_candidates.get(nid, 0.0), round(seed_sc * 0.75, 4))
        # 2b. Expand via domain terms found in seed concepts
        exp_terms: list[str] = []
        for sid in seed_ids:
            srec = by_id.get(sid)
            if srec:
                exp_terms.extend(_extract_expansion_terms(f"{srec['name']} {srec['content']}"))
        if exp_terms:
            exp_query = " ".join(dict.fromkeys(exp_terms))
            for nid, fsc in _fts_rank_map(store, exp_query, limit=20).items():
                if nid in by_id and nid not in hop1_scores:
                    hop2_candidates[nid] = max(hop2_candidates.get(nid, 0.0), round(fsc * 0.65, 4))

    if hop2_candidates:
        hops_used = 2
        top_h2_ids = [cid for cid, _ in sorted(hop2_candidates.items(), key=lambda x: -x[1])[: cfg.max_hop2_candidates]]
        if engine == "jev":
            h2_payload = [
                {
                    "id": str(cid),
                    "title": by_id[cid]["name"],
                    "text": by_id[cid]["when_to_read"] or by_id[cid]["content"][:280],
                }
                for cid in top_h2_ids
            ]
            try:
                h2_ranked = active_scorer(f"{query} (expanded via Horon co-reading)", h2_payload, cfg)
                for item in h2_ranked:
                    hop2_scores[int(item["id"])] = round(float(item["score"]) * 0.92, 4)
            except JevUnavailableError:
                hop2_scores = {cid: hop2_candidates[cid] for cid in top_h2_ids}
        else:
            hop2_scores = {cid: hop2_candidates[cid] for cid in top_h2_ids}

    merged: dict[int, tuple[float, int]] = {}
    for cid, sc in hop1_scores.items():
        merged[cid] = (sc, 1)
    for cid, sc in hop2_scores.items():
        if cid not in merged or sc > merged[cid][0]:
            merged[cid] = (sc, 2)

    hits: list[dict[str, Any]] = []
    for cid, (sc, hop) in merged.items():
        if sc <= 0.0:
            continue
        r = by_id[cid]
        # Subtle ACE empirical tie-break boost (+0.02 per verified help, capped at +0.06)
        ace_boost = min(0.06, 0.02 * int(r["help_count"]))
        final_score = round(min(1.0, sc + ace_boost), 4)
        hits.append({
            "id": cid,
            "name": r["name"],
            "kind": r["kind"],
            "role": r["role"],
            "target_id": r["target_id"],
            "score": final_score,
            "hop": hop,
            "when_to_read": r["when_to_read"],
            "content": r["content"],
            "tags": r["tags"],
            "help_count": r["help_count"],
            "block_count": r["block_count"],
            "evidence": r["evidence"],
            "suggested_next": r["suggested_next"],
        })

    hits.sort(key=lambda x: (-x["score"], x["hop"], x["id"]))
    return {
        "query": query,
        "engine": engine,
        "model": model_used,
        "fallback_reason": fallback_reason,
        "hops": hops_used,
        "hits": hits[: max(1, int(limit))],
    }

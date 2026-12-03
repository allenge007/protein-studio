"""SAG2-Wiki: Embedding-free multi-hop retrieval over Obsidian Markdown vaults using BM25 + [[wikilinks]] + JEV."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
from typing import Any

from src.memory.jev import JevConfig, JevUnavailableError, score_candidates
from src.memory.store import cjk_augmented_tokens
from .indexer import WikiIndex

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "only", "must",
    "should", "using", "used", "over", "each", "more", "than", "after", "before", "under",
    "docs", "vault", "note", "md", "yaml", "json", "http", "https", "true", "false",
    "进行", "需要", "可以", "通过", "使用", "以及", "相关", "当前", "文档", "参见", "已经", "如果", "或者",
}


def _fts_search_passages(index: WikiIndex, query: str, *, limit: int = 30) -> dict[int, float]:
    toks = [t for t in cjk_augmented_tokens(query).split() if len(t) >= 2 and t not in _STOPWORDS][:28]
    if not toks:
        return {}
    expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in toks)
    try:
        with closing(index._connect()) as con:
            rows = con.execute(
                """
                SELECT passage_id, bm25(wiki_passages_fts) AS rank
                FROM wiki_passages_fts
                WHERE wiki_passages_fts MATCH ?
                ORDER BY rank ASC LIMIT ?
                """,
                (expr, int(limit)),
            ).fetchall()
        return {int(r["passage_id"]): round(1.0 / (1.0 + 0.12 * i), 4) for i, r in enumerate(rows)}
    except Exception:
        return {}


def _lexical_overlap(query: str, text: str) -> float:
    q_toks = {t for t in cjk_augmented_tokens(query).split() if len(t) >= 2 and t not in _STOPWORDS}
    if not q_toks:
        return 0.0
    hay = f"{text.casefold()} {cjk_augmented_tokens(text)}"
    hits = sum(1 for t in q_toks if t in hay)
    return min(1.0, hits / max(1.0, len(q_toks) * 0.9))


def _extract_salient_terms(passages: list[dict[str, Any]], query: str, *, max_terms: int = 12) -> list[str]:
    """SAG2 implicit hypergraph term activation: pull salient unqueried terms from top passages."""
    q_toks = set(cjk_augmented_tokens(query).split())
    counts: Counter[str] = Counter()
    # High-priority domain identifiers (targets, engines, failure signatures, motifs)
    domain_re = re.compile(
        r"\b(?:EGFR|TNFA|GLP1R|TFR1|TL1A|TNFR1|IL7RA|RFD4|MPNN|ProteinMPNN|ESMFold2|BindCraft2|PPIFlow|"
        r"PointPolish|LocalCDR|PARTIAL_DIFFUSION|LOCAL_CDR_EVOLVE|BINDCRAFT2_DESIGN|PPIFLOW_GEN|"
        r"NO_CONTACT|CLASH_LOW_CONF|UNFOLDED_DOMAIN|INTERFACE_SLIP|SEED_SPIKE|OOM|ipSAE|pLDDT|PAE|VHH|CDR[123]?)\b",
        re.IGNORECASE,
    )
    for p in passages:
        txt = f"{p.get('heading', '')} {p.get('body', '')}"
        for dm in domain_re.findall(txt):
            tok = dm.casefold()
            if tok not in q_toks:
                counts[tok] += 3
        for tok in cjk_augmented_tokens(txt).split():
            if len(tok) >= 2 and tok not in q_toks and tok not in _STOPWORDS and not tok.isdigit():
                counts[tok] += 1
    return [tok for tok, _ in counts.most_common(max_terms)]


def search_sag_wiki(
    vault_dir: Path,
    index_db: Path,
    query: str,
    *,
    target_id: str | None = None,
    note_type: str | None = None,
    tag: str | None = None,
    max_hops: int = 2,
    limit: int = 8,
    offline: bool = False,
    jev_cfg: JevConfig | None = None,
    scorer_fn: Any | None = None,
) -> dict[str, Any]:
    """Run embedding-free SAG2 multi-hop retrieval over an Obsidian Markdown vault.

    Hop 0: FTS5 BM25 implicit passage-term hypergraph prefilter.
    Hop 1: JEV contextual decision scoring (falls back cleanly to BM25/lexical when offline).
    Hop 2..K: Dual-channel expansion via explicit Obsidian [[wikilinks]] (out + backlinks)
              AND SAG2 implicit BM25 term activation from Hop-1 evidence, reranked by JEV
              conditioned on the accumulated evidence chain.
    """
    idx = WikiIndex(index_db)
    sync_meta = idx.sync(vault_dir)

    with closing(idx._connect()) as con:
        rows = con.execute(
            """
            SELECT p.passage_id, p.rel_path, p.heading, p.line_start, p.line_end, p.body,
                   f.title, f.note_type, f.targets_json, f.tags_json, f.horon_refs_json, f.status
            FROM wiki_passages p
            JOIN wiki_files f ON f.rel_path = p.rel_path
            """
        ).fetchall()

    if not rows:
        return {
            "query": query,
            "engine": "empty",
            "model": None,
            "hops": 0,
            "sync": sync_meta,
            "expanded_terms": [],
            "hits": [],
        }

    all_passages: dict[int, dict[str, Any]] = {}
    by_path: dict[str, list[int]] = {}
    for r in rows:
        rel_p = str(r["rel_path"])
        if rel_p.startswith("_templates/") or rel_p == "log.md":
            continue
        targets = json.loads(r["targets_json"] or "[]")
        tags = json.loads(r["tags_json"] or "[]")
        if target_id and targets and target_id.upper() not in targets:
            continue
        if note_type and str(r["note_type"]) != note_type:
            continue
        if tag and tag.strip().lower() not in tags:
            continue
        pid = int(r["passage_id"])
        rec = {
            "passage_id": pid,
            "path": str(r["rel_path"]),
            "title": str(r["title"]),
            "type": str(r["note_type"]),
            "heading": str(r["heading"]),
            "line_start": int(r["line_start"]),
            "line_end": int(r["line_end"]),
            "body": str(r["body"]),
            "targets": targets,
            "tags": tags,
            "horon_refs": json.loads(r["horon_refs_json"] or "[]"),
            "status": str(r["status"] or ""),
        }
        all_passages[pid] = rec
        by_path.setdefault(rec["path"], []).append(pid)

    if not all_passages:
        return {
            "query": query,
            "engine": "empty",
            "model": None,
            "hops": 0,
            "sync": sync_meta,
            "expanded_terms": [],
            "hits": [],
        }

    # Hop 0: BM25 prefilter
    fts_map = _fts_search_passages(idx, query, limit=40)
    pre_ranked: list[tuple[float, int]] = []
    for pid, rec in all_passages.items():
        lex = _lexical_overlap(query, f"{rec['title']} {rec['heading']} {rec['body'][:600]}")
        bm = fts_map.get(pid, 0.0)
        pre = round(0.55 * lex + 0.45 * bm, 4)
        pre_ranked.append((pre, pid))
    pre_ranked.sort(key=lambda x: (-x[0], x[1]))

    cfg = jev_cfg or JevConfig()
    hop1_cap = max(12, min(30, int(cfg.max_hop1_candidates)))
    hop1_ids = [pid for _, pid in pre_ranked[:hop1_cap]]
    pre_score_map = {pid: sc for sc, pid in pre_ranked}

    active_scorer = scorer_fn or score_candidates
    engine = "bm25_fallback"
    model_used: str | None = None
    fallback_reason: str | None = "offline flag set" if offline else None

    scores: dict[int, tuple[float, int, str]] = {}  # pid -> (score, hop, via)

    if not offline and cfg.enabled:
        payload = [
            {
                "id": str(pid),
                "title": f"{all_passages[pid]['path']} :: {all_passages[pid]['heading']}",
                "text": all_passages[pid]["body"][:420],
            }
            for pid in hop1_ids
        ]
        try:
            ranked = active_scorer(query, payload, cfg)
            for item in ranked:
                pid = int(item["id"])
                scores[pid] = (round(float(item["score"]), 4), 1, "jev_bm25")
            engine = "jev"
            model_used = cfg.model
            fallback_reason = None
        except JevUnavailableError as exc:
            fallback_reason = str(exc)

    if engine != "jev":
        for pid in hop1_ids:
            sc = pre_score_map.get(pid, 0.0)
            if sc > 0.0:
                scores[pid] = (sc, 1, "bm25")

    hops_used = 1
    expanded_terms_all: list[str] = []
    max_h = max(1, min(3, int(max_hops)))

    # Hop 2..max_h: Dual-channel expansion (Obsidian [[wikilinks]] + SAG2 BM25 implicit term activation)
    for hop in range(2, max_h + 1):
        seed_thresh = cfg.hop2_seed_threshold if engine == "jev" else 0.20
        seed_pids = [
            pid for pid, (sc, h, _) in sorted(scores.items(), key=lambda x: -x[1][0])
            if h == hop - 1 and sc >= seed_thresh
        ][:4]
        if not seed_pids:
            break

        cand_pool: dict[int, tuple[float, str]] = {}

        # Channel A: Explicit Obsidian [[wikilinks]] (outgoing + backlinks)
        seed_paths = list(dict.fromkeys(all_passages[pid]["path"] for pid in seed_pids))
        for sp in seed_paths:
            seed_sc = max(scores[pid][0] for pid in seed_pids if all_passages[pid]["path"] == sp)
            linfo = idx.get_links(sp)
            neighbor_paths = [
                str(o["dst_path"]) for o in linfo["outgoing"] if o.get("dst_path")
            ] + [
                str(b["src_path"]) for b in linfo["backlinks"] if b.get("src_path")
            ]
            for np_path in dict.fromkeys(neighbor_paths):
                for npid in by_path.get(np_path, ())[:3]:
                    if npid in scores:
                        continue
                    prop_sc = round(seed_sc * 0.78, 4)
                    if npid not in cand_pool or prop_sc > cand_pool[npid][0]:
                        cand_pool[npid] = (prop_sc, f"wikilink:{Path(sp).stem}")

        # Channel B: SAG2 implicit BM25 term activation from Hop-(k-1) evidence
        seed_recs = [all_passages[pid] for pid in seed_pids]
        terms = _extract_salient_terms(seed_recs, query, max_terms=10)
        expanded_terms_all.extend(t for t in terms if t not in expanded_terms_all)
        if terms:
            term_fts = _fts_search_passages(idx, " ".join(terms), limit=20)
            for npid, fsc in term_fts.items():
                if npid not in all_passages or npid in scores:
                    continue
                prop_sc = round(fsc * 0.72, 4)
                if npid not in cand_pool or prop_sc > cand_pool[npid][0]:
                    cand_pool[npid] = (prop_sc, "term_activation")

        if not cand_pool:
            break

        hops_used = hop
        top_cands = sorted(cand_pool.items(), key=lambda x: (-x[1][0], x[0]))[: max(8, int(cfg.max_hop2_candidates))]
        if engine == "jev":
            evidence_ctx = " | ".join(
                f"{all_passages[p]['title']} ({all_passages[p]['heading']}): {all_passages[p]['body'][:160]}"
                for p in seed_pids[:3]
            )
            hop_query = f"Question: {query}\nEvidence so far: {evidence_ctx}\nDoes this passage add a missing link or conclusion?"
            h_payload = [
                {
                    "id": str(pid),
                    "title": f"{all_passages[pid]['path']} :: {all_passages[pid]['heading']}",
                    "text": all_passages[pid]["body"][:420],
                }
                for pid, _ in top_cands
            ]
            try:
                h_ranked = active_scorer(hop_query, h_payload, cfg)
                via_lookup = {pid: via for pid, (_, via) in top_cands}
                for item in h_ranked:
                    pid = int(item["id"])
                    sc = round(float(item["score"]) * 0.94, 4)
                    if sc > 0.0:
                        scores[pid] = (sc, hop, via_lookup.get(pid, "wikilink"))
            except JevUnavailableError:
                for pid, (sc, via) in top_cands:
                    scores[pid] = (sc, hop, via)
        else:
            for pid, (sc, via) in top_cands:
                scores[pid] = (sc, hop, via)

    hits: list[dict[str, Any]] = []
    for pid, (sc, hop, via) in scores.items():
        if sc <= 0.0:
            continue
        rec = all_passages[pid]
        hits.append({
            "passage_id": pid,
            "path": rec["path"],
            "title": rec["title"],
            "type": rec["type"],
            "heading": rec["heading"],
            "line_start": rec["line_start"],
            "line_end": rec["line_end"],
            "snippet": rec["body"][:360],
            "score": sc,
            "hop": hop,
            "via": via,
            "targets": rec["targets"],
            "tags": rec["tags"],
            "horon_refs": rec["horon_refs"],
        })
    hits.sort(key=lambda x: (-x["score"], x["hop"], x["passage_id"]))
    return {
        "query": query,
        "engine": engine,
        "model": model_used,
        "fallback_reason": fallback_reason,
        "hops": hops_used,
        "sync": sync_meta,
        "expanded_terms": expanded_terms_all[:12],
        "hits": hits[: max(1, int(limit))],
    }

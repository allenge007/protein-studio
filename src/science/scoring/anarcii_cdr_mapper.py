#!/usr/bin/env python3
"""Insertion-aware ANARCII/IMGT numbering -> ungapped-query CDR mapping.

This module is the insertion-aware mapper recorded by R-008, retained verbatim as
an isolated bridge component (source
``runs/changjiang_2026/TNFR1/2026-11-11_06/2_subagent_tasks/R-008/attempt_01/work/cdr_mapper.py``,
sha256 ``c15a24df92fc24498f77d6d3b7336b11dffcbbe337908c86556e8cffc992edef``).
It is NOT wired into the production pipeline and is imported only by the isolated
``src.scoring.anarcii_cdr_bridge`` and focused tests. It makes the numbering->index
step of the authorized CDR/novelty advisory executable and testable while no
ANARCII runtime is installed.

Why it differs from R-006's ``cdr_span_contract.py``
----------------------------------------------------
anarcii 2.0.8 emits insertion codes as a *repeated* integer label plus a letter
(``anarcii/inference/utils.py``: ``cdr_instertion_starts = [32, 60, 111]``,
``build_inward_list`` returns e.g. ``(111, 'A'), (112, 'B'), (112, 'A')``).
R-006's invariant 2 required ``len(set(integers)) == len(integers)`` and therefore
rejected every genuinely insertion-coded annotation as
``OFFICIAL_CDR_ANNOTATION_UNRELIABLE`` (R-007 finding 9 / memory-00006517).

The replacement invariant is on the *labels* being a valid IMGT walk
(non-decreasing integer component, duplicates only where an insertion code is
present, ``(integer, code)`` unique) and, independently, on the *mapping* being
verifiable: the non-gap residues must reproduce the query exactly, and each CDR
span must slice back to exactly the residues the numbering assigned to that CDR.

Failure is always ``NOT_EVALUATED`` with a distinct reason. Nothing here returns a
novelty verdict, a gate result or an eligibility statement.
"""
from __future__ import annotations

from typing import Any, Iterable

# IMGT CDR ranges, integer positions, from anarcii 2.0.8
# ``output_data_processing/schemes_constants.py`` region_string:
#   26 x "1" (1-26), 12 x "2" (27-38), 17 x "3" (39-55), 10 x "4" (56-65),
#   39 x "5" (66-104), 13 x "6" (105-117), 11 x "7" (118-128)
IMGT_CDR_RANGES: dict[str, tuple[int, int]] = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}

# anarcii 2.0.8 ``inference/model_runner.py``
CUTOFFS = {
    "antibody": 15,
    "shark": 24,
    "tcr": 25,
}

# Codes anarcii can emit: A..Z, then AA..ZZ (``inference/utils.py`` alphabet).
_ALPHABET = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
_ALLOWED_CODES = set(_ALPHABET) | {a + b for a in _ALPHABET for b in _ALPHABET}


class Failure(Exception):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def imgmt_region_of(position: int) -> str | None:
    for name, (lo, hi) in IMGT_CDR_RANGES.items():
        if lo <= position <= hi:
            return name
    return None


def _check_payload(result: Any, sequence: str, model: str, cutoff: float) -> tuple[list, dict]:
    if not isinstance(result, dict):
        raise Failure("ANNOTATION_STRUCTURE_INVALID", "result is not a mapping")
    for key in ("numbering", "chain_type", "score", "error", "scheme"):
        if key not in result:
            raise Failure("ANNOTATION_STRUCTURE_INVALID", f"missing key {key}")
    if result["scheme"] != "imgt":
        raise Failure("ANNOTATION_SCHEME_NOT_IMGT", f"scheme={result['scheme']!r}")
    if result["error"]:
        raise Failure("ANNOTATION_ERROR", str(result["error"]))
    numbering = result["numbering"]
    if not numbering:
        raise Failure("ANNOTATION_EMPTY", "numbering is None or empty")
    if result["chain_type"] != "H":
        raise Failure("CHAIN_TYPE_NOT_H", f"chain_type={result['chain_type']!r}")
    score = result["score"]
    if not isinstance(score, (int, float)):
        raise Failure("SCORE_MISSING", f"score={score!r}")
    # Score/cutoff check is bound to the model actually used; the pairing is
    # explicit because anarcii applies it internally with the same numbers.
    if score < cutoff:
        raise Failure("SCORE_BELOW_CUTOFF", f"score={score} < cutoff={cutoff} for model={model}")
    labels = []
    for item in numbering:
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise Failure("ANNOTATION_STRUCTURE_INVALID", f"numbering element {item!r}")
        label, res = item
        if not (isinstance(label, (tuple, list)) and len(label) == 2):
            raise Failure("ANNOTATION_STRUCTURE_INVALID", f"label {label!r}")
        pos, ins = label
        if not isinstance(pos, int):
            raise Failure("ANNOTATION_STRUCTURE_INVALID", f"non-integer position {pos!r}")
        ins = "" if ins is None else str(ins).strip()
        if ins and ins not in _ALLOWED_CODES:
            raise Failure("INSERTION_CODE_INVALID", f"code {ins!r} at {pos}")
        if not isinstance(res, str) or len(res) != 1:
            raise Failure("ANNOTATION_STRUCTURE_INVALID", f"residue {res!r} at {pos}")
        labels.append((pos, ins, res))
    return labels, result


def _check_label_walk(labels: Iterable[tuple[int, str, str]]) -> None:
    """Valid IMGT label order without forbidding insertion codes."""
    seen = set()
    prev = None
    for pos, ins, _res in labels:
        key = (pos, ins)
        if key in seen:
            raise Failure("LABEL_DUPLICATE", f"({pos},{ins!r}) repeated")
        seen.add(key)
        if prev is not None:
            ppos, pins = prev
            if pos < ppos:
                raise Failure("LABEL_ORDER", f"{pos} after {ppos}")
            if pos == ppos and not ins and not pins:
                raise Failure(
                    "LABEL_DUPLICATE_INTEGER_WITHOUT_INSERTION",
                    f"integer {pos} repeated with no insertion code on either label",
                )
        prev = (pos, ins)


def validate_and_map(
    result: dict,
    sequence: str,
    *,
    model: str,
    cutoff: float | None = None,
    scheme: str = "imgt",
) -> dict:
    """Map an anarcii result to 1-based ungapped query spans.

    Returns a record with ``status`` in {"ANNOTATED", "NOT_EVALUATED"}. A
    NOT_EVALUATED record carries one or more reasons and null spans; it is never
    a pass.
    """
    cutoff = CUTOFFS[model] if cutoff is None else cutoff
    base = {
        "status": None,
        "reasons": [],
        "detail": "",
        "model": model,
        "cutoff": cutoff,
        "span_scheme": scheme,
        "sequence_length": len(sequence),
        "annotated_length": None,
        "residue_count": None,
        "roundtrip_ok": None,
        "spans": None,
        "cdr_residues": None,
        "cdr_length": None,
        "insertions_in_cdr": None,
        "insertions_outside_cdr": None,
        "chain_type": None,
        "score": None,
    }
    try:
        labels, raw = _check_payload(result, sequence, model, cutoff)
        base["chain_type"] = raw["chain_type"]
        base["score"] = raw["score"]
        base["annotated_length"] = len(labels)

        _check_label_walk(labels)

        flat = "".join(res for _p, _i, res in labels if res != "-")
        base["residue_count"] = len(flat)
        base["roundtrip_ok"] = flat == sequence
        if not base["roundtrip_ok"]:
            raise Failure(
                "SEQUENCE_ROUNDTRIP_MISMATCH",
                f"numbered non-gap residues ({len(flat)}) do not reproduce the query ({len(sequence)})",
            )
        if len(flat) != len(sequence):
            raise Failure("RESIDUE_COUNT_MISMATCH", f"{len(flat)} != {len(sequence)}")

        # 1-based index in the ungapped query for every annotated residue.
        index_of = {}
        idx = 0
        for pos, ins, res in labels:
            if res == "-":
                continue
            idx += 1
            index_of[(pos, ins)] = idx

        per_region: dict[str, list[dict]] = {k: [] for k in IMGT_CDR_RANGES}
        outside = []
        for pos, ins, res in labels:
            if res == "-":
                continue
            region = imgmt_region_of(pos)
            rec = {"position": pos, "insertion": ins, "aa": res, "query_index": index_of[(pos, ins)]}
            if region is None:
                if ins:
                    outside.append(rec)
                continue
            per_region[region].append(rec)

        spans, cdr_res = [], {}
        last_end = 0
        for name in ("CDR1", "CDR2", "CDR3"):
            residues = per_region[name]
            if not residues:
                raise Failure("EMPTY_CDR", f"{name} contains no residues")
            idxs = [r["query_index"] for r in residues]
            if idxs != list(range(idxs[0], idxs[0] + len(idxs))):
                raise Failure("CDR_SPAN_NOT_CONTIGUOUS", f"{name} indices {idxs}")
            start, end = idxs[0], idxs[-1]
            if not (1 <= start <= end <= len(sequence)):
                raise Failure("CDR_SPAN_OUT_OF_RANGE", f"{name} {start}-{end}")
            if start <= last_end:
                raise Failure("CDR_SPANS_OVERLAP_OR_UNORDERED", f"{name} starts at {start} <= {last_end}")
            last_end = end
            sliced = sequence[start - 1 : end]
            joined = "".join(r["aa"] for r in residues)
            if sliced != joined:
                raise Failure(
                    "SPAN_SLICE_MISMATCH",
                    f"{name} slice {sliced!r} != numbered residues {joined!r}",
                )
            chars = {r["insertion"] for r in residues if r["insertion"]}
            nominal = IMGT_CDR_RANGES[name][1] - IMGT_CDR_RANGES[name][0] + 1
            distinct = len({r["position"] for r in residues})
            if distinct > nominal:
                raise Failure("CDR_POSITION_COUNT_EXCEEDS_SCHEME", f"{name} {distinct} > {nominal}")
            spans.append([start, end])
            cdr_res[name] = {
                "span": [start, end],
                "length": len(residues),
                "insertion_codes": sorted(chars),
                "distinct_positions": distinct,
            }

        total = sum(v["length"] for v in cdr_res.values())
        base.update(
            status="ANNOTATED",
            spans=spans,
            cdr_residues=cdr_res,
            cdr_length=total,
            insertions_in_cdr=sorted(
                {c for v in cdr_res.values() for c in v["insertion_codes"]}
            ),
            insertions_outside_cdr=sorted({r["insertion"] for r in outside if r["insertion"]}),
        )
        return base
    except Failure as exc:
        base.update(
            status="NOT_EVALUATED",
            reasons=[exc.reason],
            detail=exc.detail,
            spans=None,
            cdr_residues=None,
            cdr_length=None,
        )
        return base

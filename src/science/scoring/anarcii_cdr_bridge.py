#!/usr/bin/env python3
"""Isolated ANARCII -> insertion-aware IMGT CDR bridge.

Why this file exists
--------------------
R-008 wrote ``advisory_run.py`` but never called ANARCII: it only tried the import
and then wrote ``NOT_EVALUATED / OFFICIAL_CDR_ANNOTATION_RUNTIME_UNAVAILABLE`` for
every model slot.  R-009 recorded that as the concrete defect.  This module is the
missing bridge: it invokes ANARCII's ``Anarcii.number`` for a real sequence batch,
feeds each returned payload to the insertion-aware mapper, and records the mapped
1-based ungapped-query spans.

It is deliberately **isolated**.  No production module imports it, it writes no
file, it changes no candidate row, and it emits no gate, eligibility, novelty or
export verdict.  Its only outcomes are ``ANNOTATED`` (a mapping claim about the
numbering) or ``NOT_EVALUATED`` with a distinct reason (an evidence gap).  A
consumer must treat the fields it returns as advisory only.

Model/cutoff pairing is not a free choice.  ANARCII 2.0.8 coerces ``vhh``/``vnar``
to its shark model and applies cutoff 24 there; the antibody model uses cutoff 15
(``anarcii/inference/model_runner.py``).  The two models are always run as separate
bridges and are never averaged or compared to choose a favourable result.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Mapping

from .anarcii_cdr_mapper import CUTOFFS, IMGT_CDR_RANGES, validate_and_map

# ANARCII 2.0.8's own coercion: vhh/vnar -> shark (cutoff 24).
SEQUENCE_TYPE_TO_MODEL = {
    "antibody": "antibody",
    "shark": "shark",
    "vhh": "shark",
    "vnar": "shark",
}

RUNTIME_UNAVAILABLE = "OFFICIAL_CDR_ANNOTATION_RUNTIME_UNAVAILABLE"
ANNOTATION_MISSING = "ANNOTATION_MISSING"
ANNOTATION_RESULT_INVALID = "ANNOTATION_RESULT_INVALID"
ANNOTATION_RUNTIME_ERROR = "ANNOTATION_RUNTIME_ERROR"

ADVISORY_CONTRACT = "advisory_cdr_annotation_bridge_v1"


class AnnotationRuntimeUnavailable(RuntimeError):
    """ANARCII is not importable in the current interpreter."""

    reason = RUNTIME_UNAVAILABLE


def resolve_model(seq_type: str) -> str:
    """Return the ANARCII model actually used for a requested sequence type."""
    key = str(seq_type or "").lower()
    if key not in SEQUENCE_TYPE_TO_MODEL:
        raise ValueError(
            f"unsupported sequence type {seq_type!r}; "
            f"declared types are {sorted(SEQUENCE_TYPE_TO_MODEL)}"
        )
    return SEQUENCE_TYPE_TO_MODEL[key]


def load_annotator(
    seq_type: str,
    *,
    cpu: bool = True,
    ncpu: int = 1,
    mode: str = "accuracy",
    factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Construct an ANARCII annotator for the resolved model, or raise.

    ``factory`` exists so the bridge can be exercised without an installed runtime;
    it must return an object with a ``number(sequences)`` method and is recorded as
    an injected test double, never as an ANARCII measurement.  Production callers
    leave it unset so the import below is required.
    """
    model = resolve_model(seq_type)
    metadata = {
        "requested_seq_type": str(seq_type).lower(),
        "resolved_model": model,
        "cutoff": CUTOFFS[model],
        "cpu": bool(cpu),
        "ncpu": int(ncpu),
        "mode": mode,
        "annotator_origin": "injected_factory" if factory is not None else "anarcii",
    }
    if factory is not None:
        return {"annotator": factory(seq_type=model, cpu=cpu, ncpu=ncpu, mode=mode),
                **metadata}
    try:
        from anarcii import Anarcii  # type: ignore import-not-found
    except Exception as exc:  # pragma: no cover - the recorded R-008 path
        raise AnnotationRuntimeUnavailable(repr(exc)) from exc
    annotator = Anarcii(seq_type=model, cpu=cpu, ncpu=ncpu, mode=mode)
    return {"annotator": annotator, **metadata}


def _empty_record(
    candidate_id: str,
    sequence: str,
    *,
    model: str,
    cutoff: float,
    requested_seq_type: str,
    reason: str,
    detail: str = "",
    score: Any = None,
    chain_type: Any = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
        "sequence_length": len(sequence),
        "requested_seq_type": requested_seq_type,
        "model": model,
        "cutoff": cutoff,
        "scheme": "imgt",
        "status": "NOT_EVALUATED",
        "reasons": [reason],
        "detail": detail,
        "spans": None,
        "cdr_residues": None,
        "cdr_length": None,
        "insertions_in_cdr": None,
        "insertions_outside_cdr": None,
        "score": score,
        "chain_type": chain_type,
        # Consumer-facing ANARCII fields are present only for a real mapping; they
        # are never fabricated on a failure path.
        "official_cdr_numbering": None,
        "official_cdr_tool": None,
        "official_cdr_spans": None,
        "advisory_only": True,
        "gate_verdict": None,
        "eligibility_verdict": None,
        "novelty_verdict": None,
        "contract": ADVISORY_CONTRACT,
    }


def _mapped_record(
    candidate_id: str,
    sequence: str,
    mapped: Mapping[str, Any],
    *,
    model: str,
    cutoff: float,
    requested_seq_type: str,
) -> dict[str, Any]:
    record = _empty_record(
        candidate_id,
        sequence,
        model=model,
        cutoff=cutoff,
        requested_seq_type=requested_seq_type,
        reason="",
    )
    record.update(
        status=mapped["status"],
        reasons=list(mapped.get("reasons") or []),
        detail=str(mapped.get("detail") or ""),
        spans=mapped.get("spans"),
        cdr_residues=mapped.get("cdr_residues"),
        cdr_length=mapped.get("cdr_length"),
        insertions_in_cdr=mapped.get("insertions_in_cdr"),
        insertions_outside_cdr=mapped.get("insertions_outside_cdr"),
        score=mapped.get("score"),
        chain_type=mapped.get("chain_type"),
        scheme=mapped.get("span_scheme", "imgt"),
        annotated_length=mapped.get("annotated_length"),
        residue_count=mapped.get("residue_count"),
        roundtrip_ok=mapped.get("roundtrip_ok"),
    )
    if mapped["status"] == "ANNOTATED":
        record["official_cdr_numbering"] = "anarcii_imgt"
        record["official_cdr_tool"] = "ANARCII"
        record["official_cdr_spans"] = [list(span) for span in mapped["spans"]]
    return record


def map_payload(
    payload: Any,
    sequence: str,
    *,
    candidate_id: str = "",
    model: str,
    cutoff: float | None = None,
    requested_seq_type: str | None = None,
    mapper: Callable[..., dict] | None = None,
) -> dict[str, Any]:
    """Map one ANARCII result payload to a validated advisory record."""
    mapper = validate_and_map if mapper is None else mapper
    cutoff = CUTOFFS[model] if cutoff is None else cutoff
    requested_seq_type = requested_seq_type or model
    if not isinstance(payload, Mapping):
        return _empty_record(
            candidate_id, sequence, model=model, cutoff=cutoff,
            requested_seq_type=requested_seq_type,
            reason=ANNOTATION_MISSING if payload is None else ANNOTATION_RESULT_INVALID,
            detail=f"payload type {type(payload).__name__}",
        )
    mapped = mapper(payload, sequence, model=model, cutoff=cutoff)
    if not isinstance(mapped, Mapping) or mapped.get("status") not in {"ANNOTATED", "NOT_EVALUATED"}:
        return _empty_record(
            candidate_id, sequence, model=model, cutoff=cutoff,
            requested_seq_type=requested_seq_type,
            reason=ANNOTATION_RESULT_INVALID,
            detail="mapper returned no contract status",
        )
    return _mapped_record(
        candidate_id, sequence, mapped, model=model, cutoff=cutoff,
        requested_seq_type=requested_seq_type,
    )


def bridge(
    sequences: Mapping[str, str],
    *,
    seq_type: str,
    annotator_bundle: Mapping[str, Any] | None = None,
    mapper: Callable[..., dict] | None = None,
) -> dict[str, Any]:
    """Run one model over ``{candidate_id: sequence}`` and map every payload.

    A missing runtime, a raised annotator call, a missing/extra key or a malformed
    payload returns NOT_EVALUATED records.  This function never substitutes a proxy
    annotation and never averages the antibody and shark models.
    """
    model = resolve_model(seq_type)
    cutoff = CUTOFFS[model]
    report: dict[str, Any] = {
        "contract": ADVISORY_CONTRACT,
        "requested_seq_type": str(seq_type).lower(),
        "model": model,
        "cutoff": cutoff,
        "runtime_available": False,
        "annotator": None,
        "status_counts": {},
        "records": {},
        "models_averaged": False,
        "favorable_result_selected": False,
        "emits_gate_verdict": False,
    }
    if not isinstance(sequences, Mapping):
        raise TypeError("sequences must be a mapping of candidate_id -> sequence")
    if not sequences:
        raise ValueError("sequences must not be empty")
    for candidate_id, sequence in sequences.items():
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("candidate ids must be non-empty strings")
        if not isinstance(sequence, str) or not sequence:
            raise ValueError(f"candidate {candidate_id!r} has no sequence")

    if annotator_bundle is None:
        try:
            annotator_bundle = load_annotator(seq_type)
        except AnnotationRuntimeUnavailable as exc:
            report["annotator"] = {"error": str(exc), "reason": RUNTIME_UNAVAILABLE}
            for candidate_id, sequence in sequences.items():
                report["records"][candidate_id] = _empty_record(
                    candidate_id, sequence, model=model, cutoff=cutoff,
                    requested_seq_type=str(seq_type).lower(),
                    reason=RUNTIME_UNAVAILABLE, detail=str(exc),
                )
            report["status_counts"] = {"NOT_EVALUATED": len(sequences)}
            return report
        except Exception as exc:
            # Import worked but model construction/weight loading did not.  This is
            # still an evidence gap, not a licence to write a proxy annotation.
            report["annotator"] = {"error": repr(exc), "reason": ANNOTATION_RUNTIME_ERROR}
            for candidate_id, sequence in sequences.items():
                report["records"][candidate_id] = _empty_record(
                    candidate_id, sequence, model=model, cutoff=cutoff,
                    requested_seq_type=str(seq_type).lower(),
                    reason=ANNOTATION_RUNTIME_ERROR, detail=repr(exc),
                )
            report["status_counts"] = {"NOT_EVALUATED": len(sequences)}
            return report

    annotator = annotator_bundle["annotator"]
    report["runtime_available"] = True
    report["annotator"] = {
        key: value for key, value in annotator_bundle.items() if key != "annotator"
    }
    try:
        payloads = annotator.number(dict(sequences))
    except Exception as exc:
        report["annotator"]["error"] = repr(exc)
        for candidate_id, sequence in sequences.items():
            report["records"][candidate_id] = _empty_record(
                candidate_id, sequence, model=model, cutoff=cutoff,
                requested_seq_type=str(seq_type).lower(),
                reason=ANNOTATION_RUNTIME_ERROR, detail=repr(exc),
            )
        report["status_counts"] = {"NOT_EVALUATED": len(sequences)}
        return report
    if not isinstance(payloads, Mapping):
        for candidate_id, sequence in sequences.items():
            report["records"][candidate_id] = _empty_record(
                candidate_id, sequence, model=model, cutoff=cutoff,
                requested_seq_type=str(seq_type).lower(),
                reason=ANNOTATION_RESULT_INVALID,
                detail=f"number() returned {type(payloads).__name__}",
            )
        report["status_counts"] = {"NOT_EVALUATED": len(sequences)}
        return report

    extra = sorted(set(payloads) - set(sequences))
    report["ignored_payload_keys"] = extra
    for candidate_id, sequence in sequences.items():
        payload = payloads.get(candidate_id)
        if payload is None:
            record = _empty_record(
                candidate_id, sequence, model=model, cutoff=cutoff,
                requested_seq_type=str(seq_type).lower(),
                reason=ANNOTATION_MISSING,
                detail="ANARCII returned no result for this candidate",
            )
        else:
            record = map_payload(
                payload, sequence, candidate_id=candidate_id, model=model,
                cutoff=cutoff, requested_seq_type=str(seq_type).lower(),
                mapper=mapper,
            )
        report["records"][candidate_id] = record

    counts: dict[str, int] = {}
    for record in report["records"].values():
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    report["status_counts"] = counts
    return report


def official_novelty_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Consumer helper: the three recorded fields, or an empty mapping.

    Only an ANNOTATED record has a real mapping.  A NOT_EVALUATED record stays an
    evidence gap and must not acquire a proxy annotation.
    """
    if record.get("status") != "ANNOTATED":
        return {}
    if not record.get("official_cdr_spans"):
        return {}
    return {
        "official_cdr_numbering": record["official_cdr_numbering"],
        "official_cdr_tool": record["official_cdr_tool"],
        "official_cdr_spans": record["official_cdr_spans"],
    }


__all__ = [
    "ADVISORY_CONTRACT",
    "ANNOTATION_MISSING",
    "ANNOTATION_RESULT_INVALID",
    "ANNOTATION_RUNTIME_ERROR",
    "AnnotationRuntimeUnavailable",
    "CUTOFFS",
    "IMGT_CDR_RANGES",
    "RUNTIME_UNAVAILABLE",
    "SEQUENCE_TYPE_TO_MODEL",
    "bridge",
    "load_annotator",
    "map_payload",
    "official_novelty_fields",
    "resolve_model",
]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Number a real sequence batch and preserve insertion-aware IMGT evidence")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seq-type", default="antibody")
    args = parser.parse_args()
    report = bridge(json.loads(args.input.read_text()), seq_type=args.seq_type)
    args.output.write_text(json.dumps(report, indent=2))

"""Resolve immutable preparation inputs independently of a candidate's sampling strategy."""
import json
from pathlib import Path

import yaml


def dossier_version(manifest, strategy_version=1):
    # Older runs and additional sampling on existing epitopes used the original preparation.
    return int(manifest.get("strategy_inputs", {}).get(str(strategy_version), {}).get("dossier_version", 1))


def dossier_directory(run, strategy_version=1, *, manifest=None):
    run = Path(run)
    if manifest is None:
        path = run / "manifest.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
    version = dossier_version(manifest, strategy_version or 1)
    root = run / "1_target_dossier"
    return root if version == 1 else root / f"strategy_v{version:02d}"


# A window whose purpose is calibration or control measurement runs the frozen
# evaluation path only. These names are a closed vocabulary, not a substring match:
# suppressing generation must be an explicit strategy declaration. This set answers only
# "may this window derive generation plans?" -- it deliberately also covers
# ``evaluation_only``, a bounded measurement window that reuses candidates and controls
# that already exist without calibrating anything.
CONTROL_ONLY_WINDOW_TYPES = frozenset({
    "evaluation_path_calibration", "evaluation_only", "control_only",
    "control_calibration", "calibration_only", "evidence_adjudication_only",
})

# The subset that calibrates the frozen evaluation path with a declared control panel.
# A measurement-only window (``evaluation_only``) is not one of these: it answers the
# measurement obligation of designated candidates and owns no calibration question, so
# demanding a control panel of it would hold completed measurements behind a scientific
# decision the window never declared. Only an explicit calibration/control window may be
# required to declare its labelled controls before it reaches audit/review.
CALIBRATION_WINDOW_TYPES = frozenset({
    "evaluation_path_calibration", "control_only", "control_calibration", "calibration_only",
})


def declared_window_kind(strategy):
    """The strategy's declared window kind, normalized across the recorded keys.

    Prepared dossiers express the window kind as a bare ``window_type`` string, as a
    ``window_mode`` document carrying that string under ``kind`` (optionally with a
    ``generation_activated`` boolean), or as a bare ``window_kind`` string. Reading
    only one spelling silently loses the declaration, so the planner and the audit
    resolve all recorded spellings here instead of treating the others as an
    undeclared window.
    """
    if not isinstance(strategy, dict):
        return None, None
    kind = strategy.get("window_type")
    if isinstance(kind, str) and kind.strip():
        return kind, "window_type"
    mode = strategy.get("window_mode")
    if isinstance(mode, str) and mode.strip():
        return mode, "window_mode"
    if isinstance(mode, dict):
        inner = mode.get("kind")
        if isinstance(inner, str) and inner.strip():
            return inner, "window_mode.kind"
    kind = strategy.get("window_kind")
    if isinstance(kind, str) and kind.strip():
        return kind, "window_kind"
    return None, None


def declared_generation_activation(strategy):
    """The explicit ``generation_activated`` flag of a ``window_mode`` document."""
    mode = strategy.get("window_mode") if isinstance(strategy, dict) else None
    flag = mode.get("generation_activated") if isinstance(mode, dict) else None
    return flag if isinstance(flag, bool) else None


def declared_control_measurement(strategy):
    """The strategy's structured declaration of control-row measurement work, or ``None``.

    A prediction-only window usually measures candidates that already exist, which the
    S5/T2 measurement channel serves.  Control rows are different: they are not
    candidates, they never enter the candidate tables and their only dispatch route is
    the control channel (``controls/control_spec.json`` registered as a stage-C batch).
    A window that declares such work therefore owns it even when its kind only suppresses
    generation, and the controller must not audit it as if nothing were outstanding.

    Only structured, closed-vocabulary spellings count: declared ``control_panel``
    entries, a ``controls_measurement`` document, or an ``assembly.control_band_input``
    document.  ``window_mode.measurement_activated`` alone is deliberately insufficient
    because a candidate re-measurement window declares it too, and prose measurement
    contracts are never parsed into controls.
    """
    if not isinstance(strategy, dict):
        return None
    panel = strategy.get("control_panel")
    if isinstance(panel, list):
        controls = [{"control_id": item["control_id"], "control_role": item.get("control_role")}
                    for item in panel if isinstance(item, dict) and isinstance(item.get("control_id"), str)
                    and item["control_id"].strip()]
        if controls:
            return {"source": "control_panel", "declared_controls": controls}
    measurement = strategy.get("controls_measurement")
    if isinstance(measurement, dict) and measurement:
        declared = {key: measurement[key] for key in
                    ("positive_control_executed", "non_cognate", "reference_design",
                     "object", "reference_interface", "what_it_calibrates")
                    if isinstance(measurement.get(key), str)}
        return {"source": "controls_measurement", "declared_controls": [],
                "declared_object": declared}
    assembly = strategy.get("assembly")
    band = assembly.get("control_band_input") if isinstance(assembly, dict) else None
    if isinstance(band, dict) and band:
        declared = {key: band[key] for key in
                    ("target_chain_copies", "binder_chain", "total_chains", "reference_for_scoring")
                    if band.get(key) is not None}
        return {"source": "assembly.control_band_input", "declared_controls": [],
                "declared_object": declared}
    return None


def declared_generation(run, strategy_version=1, *, manifest=None):
    """The strategy's declared generation intent, normalized for the planner.

    ``None`` means the dossier predates this declaration, so the planner keeps its
    original row-budget behaviour. An explicit empty ``generator_routes`` (including
    the mapping forms ``{"routes": []}`` and ``{"opened_this_window": []}``), an
    explicit ``generation_activated: false`` or a control-only window kind declares a
    prediction/control-only window: its row allowance is not a candidate budget and
    the planner must not create de novo generation batches. Routes that are declared
    keep the existing plan derivation unchanged.
    """
    path = dossier_directory(run, strategy_version, manifest=manifest) / "design_strategy.json"
    if not path.is_file():
        return None
    try:
        strategy = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    routes = strategy.get("generator_routes")
    if isinstance(routes, dict):
        # ``opened_this_window`` is the recorded spelling of a window's route
        # declaration when it has no ``routes`` list. An explicit empty list means
        # "declared no route", not "no declaration": treating it as undeclared let
        # an evidence-adjudication-only window turn its row allowance into RFantibody
        # and ProteinMPNN batches. A non-empty list keeps its declared routes.
        if "routes" in routes:
            routes = routes.get("routes")
        elif "opened_this_window" in routes:
            routes = routes.get("opened_this_window")
        elif routes.get("candidate_budget_used") == 0:
            # A route block that records zero candidates used and opens no route is
            # an explicit empty declaration, not an undeclared window.
            routes = []
        else:
            routes = None
    window_type, _source = declared_window_kind(strategy)
    activated = declared_generation_activation(strategy)
    control_only = isinstance(window_type, str) and window_type.strip().lower() in CONTROL_ONLY_WINDOW_TYPES
    if routes is None:
        if not control_only and activated is not False:
            return None
        routes = []
    if not isinstance(routes, list):
        return None
    return {"routes": routes, "window_type": window_type, "control_only": control_only,
            "generation_allowed": bool(routes) and not control_only and activated is not False}


def declared_branches(run, strategy_version=1, *, manifest=None):
    """Branch ids the prepared dossier declares, exactly as the planner names them.

    A branch can be controlled before it owns any task because the dossier already
    prepares its epitope; an id no dossier declares still fails loudly.
    """
    path = dossier_directory(run, strategy_version, manifest=manifest) / "epitopes.yaml"
    if not path.exists():
        return []
    epitopes = yaml.safe_load(path.read_text()).get("epitopes") or []
    return [f"{epitope['epitope_id']}-v{strategy_version}" for epitope in epitopes if epitope.get("epitope_id")]

"""The single cofold/interface measurement used by candidate evaluation and control calibration.

S6 candidate evaluation and the evaluation-only control window must not drift apart: a
control is only a calibration measurement if it is scored by exactly the code path that
scores designed candidates. Both callers therefore pass their verified artifacts through
:func:`measure_prediction`; nothing here reads candidate lineage, gates or budgets.
"""
import numpy as np

from .geometry import assembly_backcheck
from .metrics import design_dockq, interface_confidence

# Recomputed fields that the control verification compares bit for bit with stored
# candidate evidence. Paths and timestamps are deliberately absent.
COMPARED_FIELDS = (
    "plddt", "ipsae_min", "ipsae_directions", "sc_dockq", "sc_dockq_status",
    "sc_dockq_coverage", "sc_dockq_interfaces", "sc_dockq_residue_map", "sc_dockq_joined_context",
    "assembly_check_status", "glycan_check_status", "assembly_clash_count", "glycan_min_dist_A",
    "alignment_positions", "alignment_rmsd_A", "alignment_rotation", "alignment_translation",
    "assembly_geometry", "observed_glycan_geometry", "unidentified_sugar_geometry",
    "competing_partner_geometry", "competing_partner_auth_chains", "glycan_coverage",
    "glycan_atom_count", "unidentified_sugar_atom_count", "clash_cutoff_A",
)


def measure_prediction(run, prediction, *, tokens, pae, plddt, metric_policy, binder_sequence,
                       epitope, destination, dossier, reference=None, reference_run=None,
                       reference_dossier=None, terminal_trim=None):
    """Measure one prediction in place-equivalent fashion for candidates and controls.

    ``reference`` is the designed backbone for a candidate or a known complex for a
    control. A non-cognate control has no reference pose for this target, so its
    design-pose self-consistency is recorded as not applicable instead of invented.
    """
    if plddt.shape != (len(tokens),) or not np.isfinite(plddt).all():
        raise ValueError("Prediction pLDDT scale and token mapping must be explicit")
    binder_ids = [c["id"] for c in prediction["input_chains"] if c["role"] == "binder"]
    if not binder_ids:
        raise ValueError("Prediction has no binder chain to measure")
    binder_indices = [t["token_index"] for t in tokens if t["chain_id"] in binder_ids]
    result = {"plddt": float(plddt[binder_indices].mean())}
    result.update(interface_confidence(pae, tokens, prediction["input_chains"],
                                       metric_policy["ipsae_pae_cutoff_A"]))
    if reference is None:
        result.update(sc_dockq=None, sc_dockq_status="NOT_APPLICABLE_NO_COGNATE_REFERENCE",
                      sc_dockq_coverage=None, sc_dockq_interfaces=None, sc_dockq_residue_map=None)
    else:
        result.update(design_dockq(prediction, reference, binder_sequence, run, destination, dossier=reference_dossier or dossier,
                                   reference_mapping=metric_policy.get("reference_mapping"),
                                   reference_run=reference_run, terminal_trim=terminal_trim))
    result.setdefault("sc_dockq_joined_context", [])
    result.update(assembly_backcheck(run, prediction, epitope, metric_policy, destination, dossier=dossier))
    return result

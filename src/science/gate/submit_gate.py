"""G0–G3 scientific eligibility. Unknown evidence is distinct from a measured failure."""
from .selection import finite

SHORTLIST_V2 = "changjiang_shortlist_v2"
LEGACY_POLICY = "strict_geometry_v1"


def shortlist_policy(campaign):
    return campaign.get("shortlist_policy", LEGACY_POLICY)


def acceptable_glycan_statuses(campaign):
    return {"PASS", "NOT_EVALUATED"} if shortlist_policy(campaign) == SHORTLIST_V2 else {"PASS"}


def threshold_gate(row, thresholds, specifications):
    missing, failures, ranking_only = [], [], []
    for metric, setting, direction in specifications:
        value, threshold = row.get(metric), thresholds.get(setting)
        if not finite(value):
            missing.append(metric)
        elif threshold is None:
            ranking_only.append(metric)
        elif (direction == "min" and value < threshold) or (direction == "max" and value > threshold):
            failures.append(metric)
    return {"status": "FAIL" if failures else "NOT_EVALUATED" if missing else "PASS",
            "failed_checks": failures, "missing_evidence": missing, "ranking_only_metrics": ranking_only}


def evaluate_gates(row, campaign):
    thresholds = campaign["protocol"].get("calibrated_thresholds", {})
    policy = shortlist_policy(campaign)
    v2 = policy == SHORTLIST_V2
    g0 = {"status": row.get("g0_status") or "NOT_EVALUATED",
          "failed_checks": row.get("t0_rejection_reasons") or [],
          "missing_evidence": [] if row.get("g0_status") in {"PASS", "FAIL"} else ["T0 checks"]}
    g1 = threshold_gate(row, thresholds, [("monomer_plddt", "min_monomer_plddt", "min"),
                                        ("monomer_sc_rmsd", "max_monomer_sc_rmsd", "max")])
    dockq_required = not v2 or thresholds.get("min_sc_dockq") is not None
    specs = [("contest_score", "min_ipsae", "min")]
    dockq_status = row.get("t2_sc_dockq_status")
    if dockq_required:
        specs.append(("t2_sc_dockq", "min_sc_dockq", "min"))
    # An incomplete measurement cannot be used against a calibrated full-reference cutoff.
    measured = row if not v2 or dockq_status == "EVALUATED" else {**row, "t2_sc_dockq": None}
    g2 = threshold_gate(measured, thresholds, specs)
    completed_dockq = dockq_status in {"EVALUATED", "PARTIAL_REFERENCE_COVERAGE", "NO_REFERENCE_INTERFACE"}
    if dockq_status != "EVALUATED" and (dockq_required or not completed_dockq):
        g2["missing_evidence"].append("complete mapped design-reference interface")
        if g2["status"] != "FAIL":
            g2["status"] = "NOT_EVALUATED"
    assembly, glycan = row.get("t2_assembly_status"), row.get("t2_glycan_status")
    geometry = [assembly, glycan]
    acceptable_glycan = acceptable_glycan_statuses(campaign)
    g3 = {"status": "FAIL" if "FAIL" in geometry else "PASS"
          if assembly == "PASS" and glycan in acceptable_glycan else "NOT_EVALUATED",
          "failed_checks": [k for k in ("t2_assembly_status", "t2_glycan_status") if row.get(k) == "FAIL"],
          "missing_evidence": [key for key, value, known in
                               (("t2_assembly_status", assembly, {"PASS", "FAIL"}),
                                ("t2_glycan_status", glycan, acceptable_glycan | {"FAIL"}))
                               if value not in known]}
    checks = {"G0": g0, "G1": g1, "G2": g2, "G3": g3}
    statuses = [v["status"] for v in checks.values()]
    risks = []
    if v2:
        g2["sc_dockq_evidence_status"] = dockq_status
        g3.update(assembly_evidence_status=assembly, glycan_evidence_status=glycan)
        if glycan == "NOT_EVALUATED" and finite(row.get("contest_score")):
            risks.append("GLYCAN_COVERAGE_UNRESOLVED")
        if dockq_status == "PARTIAL_REFERENCE_COVERAGE":
            risks.append("PARTIAL_REFERENCE_COVERAGE")
        elif dockq_status == "NO_REFERENCE_INTERFACE":
            risks.append("NO_REFERENCE_INTERFACE")
    return {"gate_status": "FAIL" if "FAIL" in statuses else "PASS" if all(s == "PASS" for s in statuses) else "NOT_EVALUATED",
            "gate_checks": checks, "shortlist_policy": policy, "assessment_risks": risks}

"""Event-driven, RSI self-regulating Research Director autopilot (Layer 0 Pi orchestrator)."""
from .autopilot import (
    build_delta_brief,
    compute_director_rsi_feedback,
    evaluate_wake_gate,
    parse_pi_json_output,
    probe_free_eligible_gpus,
    run_director_daemon,
    run_director_once,
)

__all__ = [
    "build_delta_brief",
    "compute_director_rsi_feedback",
    "evaluate_wake_gate",
    "parse_pi_json_output",
    "probe_free_eligible_gpus",
    "run_director_daemon",
    "run_director_once",
]

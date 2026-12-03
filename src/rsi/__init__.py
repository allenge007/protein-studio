"""Multi-metric verifiable RSI layer: L3a 0-token online calibration & L3b sandboxed Pareto A/B."""

from .offline import evaluate_offline_rsi_triggers, evaluate_pareto_ab, run_sandboxed_rsi_experiment
from .online import (
    calibrate_vram_budgets,
    collect_telemetry_snapshot,
    detect_and_retire_converged_arms,
    reallocate_ucb_priorities,
    run_online_rsi_cycle,
)

__all__ = [
    "calibrate_vram_budgets",
    "collect_telemetry_snapshot",
    "detect_and_retire_converged_arms",
    "evaluate_offline_rsi_triggers",
    "evaluate_pareto_ab",
    "reallocate_ucb_priorities",
    "run_online_rsi_cycle",
    "run_sandboxed_rsi_experiment",
]

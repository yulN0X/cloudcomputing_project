"""Policy registry and helper runner for baselines and ablations."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

from .models import CachePlan, RunMetrics, TaskConfig
from .simulator import TrainingSimulator

POLICY_LABELS: Dict[str, str] = {
    "epoch_no_cache": "Epoch Ckpt (No Cache)",
    "static_young_no_cache": "Static Young/Daly (No Cache)",
    "naive_cache_all": "Naive Cache-All + Static Ckpt",
    "dynamic_stage_aware": "Proposed Dynamic Stage-Aware",
    "ablation_no_warmup_isolator": "Ablation: w/o Warm-up Isolator",
    "ablation_no_fast_filter": "Ablation: w/o If-Else Fast Filter",
    "ablation_static_ckpt_interval": "Ablation: Static Ckpt Interval",
}


def run_policy(
    simulator: TrainingSimulator,
    task: TaskConfig,
    policy: str,
    regime_name: str,
    regime_cfg: Dict,
    budget_tier: str,
    seed: int,
    trace_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[RunMetrics, Optional[CachePlan]]:
    """Run a single named baseline, proposed, or ablation policy."""
    if policy not in POLICY_LABELS:
        raise ValueError(f"Unknown policy: {policy}")
    return simulator.run(
        task=task,
        policy=policy,
        regime_name=regime_name,
        regime_cfg=regime_cfg,
        budget_tier=budget_tier,
        seed=seed,
        trace_callback=trace_callback,
    )

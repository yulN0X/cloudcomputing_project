"""Shared data models for the task-agnostic caching and checkpointing engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class PipelineStage:
    """Represents a single measurable stage in an arbitrary ML training pipeline."""

    name: str
    category: str
    mean_ms: float
    std_ms: float
    save_ms: float
    load_ms: float
    size_mb: float
    reusable: bool
    is_model_compute: bool = False


@dataclass
class TaskConfig:
    """Configuration for a benchmark or generalization ML workload."""

    task_id: str
    display_name: str
    model_name: str
    dataset_citation: str
    is_generalization_task: bool
    steps_per_epoch: int
    epochs: int
    step1_connect_mean_ms: float
    step1_connect_std_ms: float
    step2_connect_mean_ms: float
    step2_connect_std_ms: float
    checkpoint_write_ms: float
    checkpoint_write_std_ms: float
    checkpoint_read_ms: float
    checkpoint_read_std_ms: float
    cache_budgets_mb: Dict[str, float]
    stages: List[PipelineStage]


@dataclass
class StageRuntimeStats:
    """Online profiled statistics for a single pipeline stage."""

    name: str
    samples_ms: List[float] = field(default_factory=list)
    mean_ms: float = 0.0
    last_updated_step: int = 0

    def update(self, value_ms: float, step_idx: int) -> None:
        """Append a steady-state observation and update the running mean."""
        self.samples_ms.append(value_ms)
        self.mean_ms = sum(self.samples_ms) / len(self.samples_ms)
        self.last_updated_step = step_idx


@dataclass
class FilterDecision:
    """Auditable Layer-2 rule-based decision for a candidate stage."""

    stage_name: str
    accepted: bool
    reason: str
    profiled_mean_ms: float
    predicted_benefit_ms: float
    size_mb: float


@dataclass
class CachePlan:
    """Output of the Layer-3A Dynamic Programming cache selector."""

    selected_stages: List[str]
    rejected_stages: Dict[str, str]
    decisions: List[FilterDecision]
    used_budget_mb: float
    total_budget_mb: float
    predicted_total_savings_ms: float
    dp_runtime_ms: float


@dataclass
class RunMetrics:
    """Mutually exclusive timing and decision metrics from one complete run."""

    task_id: str
    policy: str
    regime: str
    budget_tier: str
    seed: int
    total_steps: int
    epochs: int
    connect_init_s: float
    steady_compute_s: float
    cache_io_s: float
    checkpoint_write_s: float
    recovery_replay_s: float
    total_completion_s: float
    num_checkpoints: int
    num_failures: int
    final_ckpt_interval_steps: int
    cache_used_mb: float
    cache_budget_mb: float
    cached_stages: List[str]
    skipped_short_stages: List[str]
    spike_steps_filtered: int
    dp_runtime_ms: float
    reopt_count: int

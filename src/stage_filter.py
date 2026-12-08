"""Layer 2: Lightweight rule-based (if-else) fast-reject stage filter."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .models import FilterDecision, PipelineStage


class FastStageFilter:
    """Explicit rule-based guard that rejects short, non-reusable, or net-negative stages.

    Only stages that are both long enough to dominate serialization costs and
    mathematically profitable over remaining epoch reuses pass to the Layer-3
    Dynamic Programming optimizer.
    """

    def __init__(
        self,
        min_relative_share: float = 0.06,
        min_absolute_ms: float = 8.0,
    ) -> None:
        self.min_relative_share = min_relative_share
        self.min_absolute_ms = min_absolute_ms

    def filter_stages(
        self,
        stages: List[PipelineStage],
        profiled_means_ms: Dict[str, float],
        remaining_reuses: int,
        cache_budget_mb: float,
    ) -> Tuple[List[Tuple[PipelineStage, float]], List[FilterDecision]]:
        """Screen all stages using deterministic if-else rules.

        Args:
            stages: Ordered list of pipeline stages for the active task.
            profiled_means_ms: Steady-state mean durations measured after Layer 1.
            remaining_reuses: Expected number of future epoch reuses per sample.
            cache_budget_mb: Maximum cache capacity in megabytes.

        Returns:
            (candidates, decisions): Surviving (stage, net_benefit_ms) tuples and
            complete audit log of acceptance/rejection decisions.
        """
        total_step_ms = sum(
            max(0.0, profiled_means_ms.get(s.name, s.mean_ms)) for s in stages
        )
        total_step_ms = max(total_step_ms, 1e-6)

        candidates: List[Tuple[PipelineStage, float]] = []
        decisions: List[FilterDecision] = []

        for stage in stages:
            mu_i = max(0.0, profiled_means_ms.get(stage.name, stage.mean_ms))
            # Net savings per sample across remaining reuses if cached once
            benefit_ms = (
                remaining_reuses * (mu_i - stage.load_ms) - stage.save_ms
            )

            if not stage.reusable or stage.is_model_compute:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="non_reusable",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=0.0,
                        size_mb=stage.size_mb,
                    )
                )
            elif mu_i < self.min_absolute_ms:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="too_short_absolute",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
            elif (mu_i / total_step_ms) < self.min_relative_share:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="too_short_relative",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
            elif (stage.save_ms + stage.load_ms) >= mu_i:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="overhead_exceeds_compute",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
            elif benefit_ms <= 0.0:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="non_positive_net_benefit",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
            elif stage.size_mb > cache_budget_mb:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=False,
                        reason="exceeds_budget",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
            else:
                decisions.append(
                    FilterDecision(
                        stage_name=stage.name,
                        accepted=True,
                        reason="accepted_for_dp",
                        profiled_mean_ms=mu_i,
                        predicted_benefit_ms=benefit_ms,
                        size_mb=stage.size_mb,
                    )
                )
                candidates.append((stage, benefit_ms))

        return candidates, decisions

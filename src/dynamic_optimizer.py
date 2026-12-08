"""Layer 3: 0-1 Knapsack Dynamic Programming cache selector & online checkpoint scheduler."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

from .models import CachePlan, FilterDecision, PipelineStage


class DPStageCacheOptimizer:
    """Layer 3A: Solves budgeted selective stage caching via 0-1 Knapsack DP."""

    def __init__(self, knapsack_step_mb: float = 5.0) -> None:
        self.knapsack_step_mb = max(1.0, knapsack_step_mb)

    def optimize(
        self,
        candidates: List[Tuple[PipelineStage, float]],
        all_decisions: List[FilterDecision],
        cache_budget_mb: float,
    ) -> CachePlan:
        """Select the exact subset of expensive stages maximizing time savings within budget."""
        t0 = time.perf_counter()

        capacity_units = int(math.floor(cache_budget_mb / self.knapsack_step_mb))
        rejected: Dict[str, str] = {
            d.stage_name: d.reason for d in all_decisions if not d.accepted
        }

        if not candidates or capacity_units <= 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CachePlan(
                selected_stages=[],
                rejected_stages=rejected,
                decisions=all_decisions,
                used_budget_mb=0.0,
                total_budget_mb=cache_budget_mb,
                predicted_total_savings_ms=0.0,
                dp_runtime_ms=elapsed_ms,
            )

        n = len(candidates)
        weights = [
            max(1, int(math.ceil(stage.size_mb / self.knapsack_step_mb)))
            for stage, _ in candidates
        ]
        values = [benefit for _, benefit in candidates]

        # Standard 2D DP table for exact backtracking
        dp = [[0.0] * (capacity_units + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            w_i = weights[i - 1]
            v_i = values[i - 1]
            for cap in range(capacity_units + 1):
                best = dp[i - 1][cap]
                if w_i <= cap:
                    cand = dp[i - 1][cap - w_i] + v_i
                    if cand > best:
                        best = cand
                dp[i][cap] = best

        selected: List[str] = []
        used_mb = 0.0
        cap = capacity_units
        for i in range(n, 0, -1):
            if dp[i][cap] > dp[i - 1][cap] + 1e-12:
                stage, _ = candidates[i - 1]
                selected.append(stage.name)
                used_mb += stage.size_mb
                cap -= weights[i - 1]

        selected.reverse()
        for stage, _ in candidates:
            if stage.name not in selected:
                rejected[stage.name] = "pruned_by_dp_budget"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return CachePlan(
            selected_stages=selected,
            rejected_stages=rejected,
            decisions=all_decisions,
            used_budget_mb=used_mb,
            total_budget_mb=cache_budget_mb,
            predicted_total_savings_ms=dp[n][capacity_units],
            dp_runtime_ms=elapsed_ms,
        )


class DynamicCheckpointScheduler:
    """Layer 3B: Online Bayesian failure-rate & cache-aware checkpoint scheduler."""

    def __init__(
        self,
        initial_write_cost_s: float,
        initial_restart_cost_s: float = 2.0,
        prior_lambda_per_s: float = 0.025,
        prior_weight_s: float = 20.0,
        ewma_alpha: float = 0.30,
        min_ckpt_overhead_multiple: float = 1.5,
    ) -> None:
        self.write_cost_ewma_s = max(0.05, initial_write_cost_s)
        self.restart_cost_ewma_s = max(0.05, initial_restart_cost_s)
        self.prior_lambda_per_s = max(1e-5, prior_lambda_per_s)
        self.prior_weight_s = max(1.0, prior_weight_s)
        self.ewma_alpha = ewma_alpha
        self.min_ckpt_overhead_multiple = min_ckpt_overhead_multiple
        self.observed_failures = 0
        self.active_wall_time_s = 0.0
        self.has_write_sample = False
        self.has_restart_sample = False

    def record_active_time(self, dt_s: float) -> None:
        """Accumulate non-downtime exposed wall-clock time."""
        self.active_wall_time_s += max(0.0, dt_s)

    def record_failure(self) -> None:
        """Update failure count for online Bayesian failure-rate shrinkage."""
        self.observed_failures += 1

    def record_recovery(self, observed_restart_s: float) -> None:
        """Update restart + checkpoint-load recovery overhead via EWMA."""
        if not self.has_restart_sample:
            self.restart_cost_ewma_s = max(0.05, observed_restart_s)
            self.has_restart_sample = True
        else:
            self.restart_cost_ewma_s = (
                (1.0 - self.ewma_alpha) * self.restart_cost_ewma_s
                + self.ewma_alpha * max(0.05, observed_restart_s)
            )

    def record_checkpoint_write(self, observed_write_s: float) -> None:
        """Update checkpoint persistence cost via EWMA."""
        if not self.has_write_sample:
            self.write_cost_ewma_s = observed_write_s
            self.has_write_sample = True
        else:
            self.write_cost_ewma_s = (
                (1.0 - self.ewma_alpha) * self.write_cost_ewma_s
                + self.ewma_alpha * observed_write_s
            )

    def failure_rate_per_s(self) -> float:
        """Bayesian-shrinkage failure rate estimate lambda_hat with smooth floor."""
        num = self.observed_failures + self.prior_lambda_per_s * self.prior_weight_s
        den = self.active_wall_time_s + self.prior_weight_s
        posterior = num / den
        return max(0.80 * self.prior_lambda_per_s, posterior)

    def compute_step_interval(
        self,
        effective_step_s: float,
        raw_step_s: float,
        steps_per_epoch: int,
    ) -> Tuple[int, float, float]:
        """Compute optimal checkpoint interval via exact renewal-reward minimization.

        Minimizes J(tau) = ((1/lambda_hat + R_hat) * (exp(lambda_hat*(tau + C_hat)) - 1)) / tau
        over tau in [min_ckpt_overhead_multiple * C_hat, tau_epoch].
        """
        eff_s = max(1e-4, effective_step_s)
        raw_s = max(eff_s, raw_step_s)
        alpha = eff_s / raw_s
        lam = self.failure_rate_per_s()
        c_s = self.write_cost_ewma_s
        r_s = self.restart_cost_ewma_s

        tau_min = max(eff_s, self.min_ckpt_overhead_multiple * c_s)
        tau_max = max(tau_min + eff_s, steps_per_epoch * eff_s)

        best_tau = tau_min
        best_obj = float("inf")
        grid_n = 60
        for g in range(grid_n):
            tau = tau_min + (tau_max - tau_min) * (g / max(1, grid_n - 1))
            exponent = min(50.0, lam * (tau + c_s))
            obj = ((1.0 / lam) + r_s) * math.expm1(exponent) / tau
            if obj < best_obj:
                best_obj = obj
                best_tau = tau

        steps = max(1, min(steps_per_epoch, int(round(best_tau / eff_s))))
        return steps, best_tau, alpha

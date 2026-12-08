"""Layer 1: Epoch-start connection spike and warm-up isolator."""

from __future__ import annotations

from statistics import median
from typing import List, Tuple


class EpochWarmupIsolator:
    """Separates epoch-start connection/cold-start latency from steady-state step timing.

    Cloud ML workloads experience sharp latency spikes during the opening steps of an
    epoch (storage bucket handshakes, DataLoader worker spawning, CUDA context setup).
    This isolator combines a deterministic warm-up guard with a robust Median Absolute
    Deviation (MAD) outlier detector so connection overhead never distorts stage
    profiling or checkpoint interval calculations.
    """

    def __init__(self, warmup_steps: int = 2, mad_kappa: float = 3.5) -> None:
        self.warmup_steps = warmup_steps
        self.mad_kappa = mad_kappa
        self.steady_step_history_ms: List[float] = []
        self.isolated_connect_ms: float = 0.0
        self.spike_steps_filtered: int = 0

    def observe_step(
        self, step_in_epoch: int, total_step_ms: float, is_post_restart: bool = False
    ) -> Tuple[bool, float]:
        """Classify whether a step is dominated by connection/init overhead.

        Args:
            step_in_epoch: 0-indexed step within the current epoch.
            total_step_ms: Observed wall-clock duration of the step in milliseconds.
            is_post_restart: True when this step immediately follows a failure restart.

        Returns:
            (is_spike, estimated_excess_ms): True if the step should be quarantined
            from steady-state stage profiling, plus estimated excess connection time.
        """
        if step_in_epoch < self.warmup_steps or is_post_restart:
            baseline = self.steady_median_ms()
            excess = max(0.0, total_step_ms - baseline) if baseline > 0.0 else total_step_ms * 0.75
            self.isolated_connect_ms += excess
            self.spike_steps_filtered += 1
            return True, excess

        if len(self.steady_step_history_ms) >= 6:
            med = median(self.steady_step_history_ms)
            deviations = [abs(x - med) for x in self.steady_step_history_ms]
            mad = max(median(deviations), 0.05 * med, 1.0)
            threshold = med + self.mad_kappa * 1.4826 * mad
            if total_step_ms > threshold:
                excess = max(0.0, total_step_ms - med)
                self.isolated_connect_ms += excess
                self.spike_steps_filtered += 1
                return True, excess

        self.steady_step_history_ms.append(total_step_ms)
        return False, 0.0

    def steady_median_ms(self) -> float:
        """Return robust median step duration from non-spike observations."""
        if not self.steady_step_history_ms:
            return 0.0
        return float(median(self.steady_step_history_ms))

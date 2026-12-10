"""Framework-agnostic public wrapper for the 3-layer caching & checkpointing engine.

Allows any external user or ML training loop (PyTorch, TensorFlow, JAX, scikit-learn,
or custom Python ETL) to attach arbitrary preprocessing stages and automatically enable:
  - Layer 1: Epoch-start connection latency & MAD spike isolation (EpochWarmupIsolator)
  - Layer 2: Deterministic O(1) fast-rejection of short/non-reusable stages (FastStageFilter)
  - Layer 3A: Bounded 0-1 Knapsack DP selective stage caching (DPStageCacheOptimizer + BoundedStageCache)
  - Layer 3B: Online Bayesian renewal-reward checkpoint scheduling (DynamicCheckpointScheduler)
"""

from __future__ import annotations

import inspect
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .dynamic_optimizer import DPStageCacheOptimizer, DynamicCheckpointScheduler
from .models import CachePlan, PipelineStage
from .real_stage_cache import BoundedStageCache
from .stage_filter import FastStageFilter
from .warmup_isolator import EpochWarmupIsolator


@dataclass
class StageSpec:
    """Declarative specification for one user-registered pipeline stage."""

    name: str
    fn: Callable[..., Any]
    reusable: bool = True
    is_model_compute: bool = False
    required_by_model: bool = True
    accepts_ctx: bool = True


def _callable_accepts_two_args(fn: Callable[..., Any]) -> bool:
    """Detect whether a stage callable expects (sample_id, ctx) or just (sample_id)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return has_varargs or len(positional) >= 2


class AdaptiveTrainingRuntime:
    """Plug-and-play runtime wrapping the task-agnostic 3-layer optimization engine.

    Example:
        rt = AdaptiveTrainingRuntime(cache_budget_mb=256.0, ckpt_path="ckpt.pt")
        rt.register_stage("parse_meta", parse_fn, reusable=True, required_by_model=False)
        rt.register_stage("decode_heavy", decode_fn, reusable=True, required_by_model=True)
        rt.register_stage("random_aug", aug_fn, reusable=False, required_by_model=True)
        resumed, state = rt.resume_if_exists(my_load_fn)
    """

    def __init__(
        self,
        cache_budget_mb: float = 512.0,
        cache_tier: str = "disk",
        cache_dir: Optional[str] = None,
        ckpt_path: str = "adaptive_checkpoint.pt",
        expected_mtbf_s: float = 180.0,
        warmup_steps: int = 2,
        mad_kappa: float = 3.5,
        min_relative_share: float = 0.06,
        min_absolute_ms: float = 8.0,
        knapsack_step_mb: float = 5.0,
        profile_warmup_steps: int = 4,
        initial_write_cost_s: float = 1.5,
        initial_restart_cost_s: float = 2.5,
    ) -> None:
        self.cache_budget_mb = float(cache_budget_mb)
        self.cache_tier = cache_tier
        self.ckpt_path = ckpt_path
        self.expected_mtbf_s = max(5.0, float(expected_mtbf_s))
        self.warmup_steps = int(warmup_steps)
        self.profile_warmup_steps = max(1, int(profile_warmup_steps))

        self._owns_cache_dir = cache_dir is None
        self._cache_dir = (
            tempfile.mkdtemp(prefix="adaptive_stage_cache_")
            if cache_dir is None
            else cache_dir
        )
        self.stage_cache = BoundedStageCache(
            budget_mb=self.cache_budget_mb,
            tier=self.cache_tier,
            cache_dir=self._cache_dir,
        )

        # Unmodified 3-layer optimization engine
        self.isolator = EpochWarmupIsolator(warmup_steps=warmup_steps, mad_kappa=mad_kappa)
        self.stage_filter = FastStageFilter(
            min_relative_share=min_relative_share,
            min_absolute_ms=min_absolute_ms,
        )
        self.dp_opt = DPStageCacheOptimizer(knapsack_step_mb=knapsack_step_mb)
        self.ckpt_sched = DynamicCheckpointScheduler(
            initial_write_cost_s=initial_write_cost_s,
            initial_restart_cost_s=initial_restart_cost_s,
            prior_lambda_per_s=1.0 / self.expected_mtbf_s,
            prior_weight_s=20.0,
            min_ckpt_overhead_multiple=1.5,
        )

        self._stages: List[StageSpec] = []
        self._stage_map: Dict[str, StageSpec] = {}
        self.selected_cached: Set[str] = set()
        self.active_plan: Optional[CachePlan] = None

        # Per-batch uncached compute profiling & measured serialization costs
        self._profile_means: Dict[str, float] = {"model_forward_backward": 0.0}
        self._profile_counts: Dict[str, int] = {"model_forward_backward": 0}
        self._measured_epoch_mb: Dict[str, float] = {"model_forward_backward": 0.0}
        self._measured_save_ms: Dict[str, float] = {"model_forward_backward": 0.0}
        self._measured_load_ms: Dict[str, float] = {"model_forward_backward": 0.0}

        # Pending batch metrics populated by prepare_batch() and consumed by after_step()
        self._last_batch_stage_ms: Dict[str, float] = {}
        self._last_batch_had_miss: Dict[str, bool] = {}
        self._last_batch_hit_count: Dict[str, int] = {}
        self._last_batch_cache_s: float = 0.0

        # Online runtime counters
        self.ckpt_interval_steps: Optional[int] = None
        self.steps_since_ckpt: int = 0
        self.num_checkpoints: int = 0
        self.num_resumes: int = 0
        self.total_active_s: float = 0.0
        self.total_checkpoint_write_s: float = 0.0
        self.total_reload_s: float = 0.0
        self._post_restart: bool = False

    def __enter__(self) -> "AdaptiveTrainingRuntime":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def register_stage(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        reusable: bool = True,
        is_model_compute: bool = False,
        required_by_model: bool = True,
    ) -> "AdaptiveTrainingRuntime":
        """Register an ordered preprocessing stage callable."""
        if name in self._stage_map:
            raise ValueError(f"Stage '{name}' is already registered.")
        spec = StageSpec(
            name=name,
            fn=fn,
            reusable=bool(reusable),
            is_model_compute=bool(is_model_compute),
            required_by_model=bool(required_by_model),
            accepts_ctx=_callable_accepts_two_args(fn),
        )
        self._stages.append(spec)
        self._stage_map[name] = spec
        self._profile_means[name] = 0.0
        self._profile_counts[name] = 0
        self._measured_epoch_mb[name] = 0.0
        self._measured_save_ms[name] = 2.0
        self._measured_load_ms[name] = 1.0
        return self

    def resume_if_exists(self, load_fn: Callable[[str], Any]) -> Tuple[bool, Any]:
        """Restore training state if ckpt_path exists and record recovery telemetry."""
        if not self.ckpt_path or not os.path.exists(self.ckpt_path):
            return False, None
        t0 = time.perf_counter()
        restored = load_fn(self.ckpt_path)
        reload_s = time.perf_counter() - t0
        self.total_reload_s += reload_s
        self.num_resumes += 1
        self.steps_since_ckpt = 0
        self._post_restart = True
        self.ckpt_sched.record_failure()
        self.ckpt_sched.record_recovery(reload_s)
        return True, restored

    def _invoke_stage(self, spec: StageSpec, sample_id: Any, ctx: Dict[str, Any]) -> Any:
        if spec.accepts_ctx:
            return spec.fn(sample_id, ctx)
        return spec.fn(sample_id)

    def prepare_batch(
        self,
        sample_ids: Sequence[Any],
        *,
        total_dataset_size: int,
    ) -> List[Dict[str, Any]]:
        """Execute or retrieve cached stages for a batch with exact uncached timing."""
        batch_size = max(1, len(sample_ids))
        dataset_n = max(batch_size, int(total_dataset_size))
        stage_names = [s.name for s in self._stages]
        required_names = [s.name for s in self._stages if s.required_by_model]

        step_stage_ms: Dict[str, float] = {n: 0.0 for n in stage_names}
        had_miss: Dict[str, bool] = {n: False for n in stage_names}
        hit_count: Dict[str, int] = {n: 0 for n in stage_names}
        step_cache_s = 0.0
        batch_items: List[Dict[str, Any]] = []

        for sample_id in sample_ids:
            skey = str(sample_id)
            ctx: Dict[str, Any] = {}

            # Pre-check cached model-required stages so upstream decoders can be skipped on hit
            if self.selected_cached:
                for spec in self._stages:
                    if spec.required_by_model and spec.reusable and spec.name in self.selected_cached:
                        hit, cached_val, load_ms = self.stage_cache.get(spec.name, skey)
                        if hit:
                            ctx[spec.name] = cached_val
                            step_cache_s += load_ms / 1000.0
                            hit_count[spec.name] += 1
                            self._measured_load_ms[spec.name] = (
                                0.7 * self._measured_load_ms[spec.name]
                                + 0.3 * max(0.3, load_ms * batch_size)
                            )

            if required_names and all(rn in ctx for rn in required_names):
                batch_items.append(ctx)
                continue

            for pos, spec in enumerate(self._stages):
                sname = spec.name
                if sname in ctx:
                    continue

                if not spec.required_by_model:
                    downstream_req = [
                        ds.name for ds in self._stages[pos + 1 :] if ds.required_by_model
                    ]
                    if downstream_req and all(dn in ctx for dn in downstream_req):
                        continue

                if spec.reusable and sname in self.selected_cached:
                    hit, cached_val, load_ms = self.stage_cache.get(sname, skey)
                    if hit:
                        ctx[sname] = cached_val
                        step_cache_s += load_ms / 1000.0
                        hit_count[sname] += 1
                        self._measured_load_ms[sname] = (
                            0.7 * self._measured_load_ms[sname]
                            + 0.3 * max(0.3, load_ms * batch_size)
                        )
                        continue

                t0 = time.perf_counter()
                val = self._invoke_stage(spec, sample_id, ctx)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ctx[sname] = val
                step_stage_ms[sname] += dt_ms
                had_miss[sname] = True

                nbytes = 0
                save_ms = 0.0
                if spec.reusable and sname in self.selected_cached:
                    save_ms, nbytes = self.stage_cache.put(sname, skey, val)
                    step_cache_s += save_ms / 1000.0
                elif spec.reusable and self._measured_epoch_mb[sname] == 0.0:
                    t_ser0 = time.perf_counter()
                    raw_b = self.stage_cache._serialize(val)
                    ser_ms = (time.perf_counter() - t_ser0) * 1000.0
                    nbytes = len(raw_b)
                    save_ms = max(0.2, ser_ms)

                if nbytes > 0 and self._measured_epoch_mb[sname] == 0.0:
                    self._measured_epoch_mb[sname] = (nbytes * dataset_n) / (1024.0 * 1024.0)
                    self._measured_save_ms[sname] = max(0.5, save_ms * batch_size)
                    self._measured_load_ms[sname] = max(0.3, save_ms * 0.5 * batch_size)

            batch_items.append(ctx)

        self._last_batch_stage_ms = step_stage_ms
        self._last_batch_had_miss = had_miss
        self._last_batch_hit_count = hit_count
        self._last_batch_cache_s = step_cache_s
        return batch_items

    def prepare_sample(self, sample_id: Any, *, total_dataset_size: int) -> Dict[str, Any]:
        """Convenience single-sample variant of prepare_batch()."""
        return self.prepare_batch([sample_id], total_dataset_size=total_dataset_size)[0]

    def _recompute_ckpt_interval(self, epoch_idx: int, steps_per_epoch: int) -> int:
        eff_s = sum(
            (
                (self._measured_load_ms[s.name] / 1000.0)
                if (s.name in self.selected_cached and epoch_idx > 0)
                else (self._profile_means[s.name] / 1000.0)
            )
            for s in self._stages
        ) + (self._profile_means["model_forward_backward"] / 1000.0)
        raw_s = sum(self._profile_means.values()) / 1000.0
        interval, _, _ = self.ckpt_sched.compute_step_interval(
            eff_s, raw_s, max(1, steps_per_epoch)
        )
        return interval

    def after_step(
        self,
        *,
        epoch_idx: int,
        step_in_epoch: int,
        total_epochs: int,
        steps_per_epoch: int,
        model_compute_s: float,
        save_fn: Callable[[str, Dict[str, Any]], None],
        global_step: Optional[int] = None,
        connect_s: float = 0.0,
    ) -> Dict[str, Any]:
        """Run Layers 1-3 after one training step and checkpoint when optimal."""
        gstep = (
            int(global_step)
            if global_step is not None
            else (epoch_idx * steps_per_epoch + step_in_epoch)
        )
        total_steps = max(1, total_epochs * steps_per_epoch)

        data_compute_s = sum(self._last_batch_stage_ms.values()) / 1000.0
        step_dt_s = max(0.0, connect_s) + data_compute_s + max(0.0, model_compute_s) + self._last_batch_cache_s
        self.total_active_s += step_dt_s

        # Layer 1: Epoch-start connection & MAD spike isolation
        is_spike, _ = self.isolator.observe_step(
            step_in_epoch=step_in_epoch,
            total_step_ms=step_dt_s * 1000.0,
            is_post_restart=self._post_restart,
        )
        self._post_restart = False
        self.ckpt_sched.record_active_time(step_dt_s)

        if not is_spike:
            for spec in self._stages:
                sname = spec.name
                if self._last_batch_hit_count.get(sname, 0) == 0 and self._last_batch_had_miss.get(sname, False):
                    self._profile_counts[sname] += 1
                    n = self._profile_counts[sname]
                    self._profile_means[sname] += (
                        self._last_batch_stage_ms[sname] - self._profile_means[sname]
                    ) / n
            self._profile_counts["model_forward_backward"] += 1
            n_m = self._profile_counts["model_forward_backward"]
            self._profile_means["model_forward_backward"] += (
                model_compute_s * 1000.0 - self._profile_means["model_forward_backward"]
            ) / n_m

        # Layer 2 + Layer 3A: Filter & Knapsack DP cache plan once profiled
        min_count = min(self._profile_counts.values()) if self._profile_counts else 0
        if min_count >= self.profile_warmup_steps and (
            self.active_plan is None or step_in_epoch == self.warmup_steps
        ):
            stages_obj = [
                PipelineStage(
                    name=s.name,
                    category="io_preprocess" if s.reusable else "stochastic",
                    mean_ms=self._profile_means[s.name],
                    std_ms=0.0,
                    save_ms=self._measured_save_ms[s.name],
                    load_ms=self._measured_load_ms[s.name],
                    size_mb=max(0.1, self._measured_epoch_mb[s.name]) if s.reusable else 0.0,
                    reusable=s.reusable,
                    is_model_compute=s.is_model_compute,
                )
                for s in self._stages
            ] + [
                PipelineStage(
                    name="model_forward_backward",
                    category="model_compute",
                    mean_ms=self._profile_means["model_forward_backward"],
                    std_ms=0.0,
                    save_ms=0.0,
                    load_ms=0.0,
                    size_mb=0.0,
                    reusable=False,
                    is_model_compute=True,
                )
            ]
            rem_reuses = max(1, total_epochs - epoch_idx - 1)
            cands, decs = self.stage_filter.filter_stages(
                stages_obj, self._profile_means, rem_reuses, self.cache_budget_mb
            )
            self.active_plan = self.dp_opt.optimize(cands, decs, self.cache_budget_mb)
            self.selected_cached = set(self.active_plan.selected_stages)
            self.ckpt_interval_steps = self._recompute_ckpt_interval(epoch_idx, steps_per_epoch)

        if self.ckpt_interval_steps is None:
            self.ckpt_interval_steps = max(2, steps_per_epoch // 2)

        self.steps_since_ckpt += 1
        is_final_step = (gstep + 1) >= total_steps
        should_ckpt = (self.steps_since_ckpt >= self.ckpt_interval_steps) or is_final_step
        write_s = 0.0

        if should_ckpt:
            meta = {
                "epoch": epoch_idx,
                "step_in_epoch": step_in_epoch,
                "global_step": gstep + 1,
                "selected_stages": sorted(self.selected_cached),
                "ckpt_interval_steps": self.ckpt_interval_steps,
            }
            parent = os.path.dirname(os.path.abspath(self.ckpt_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = self.ckpt_path + ".tmp"
            t0 = time.perf_counter()
            save_fn(tmp_path, meta)
            if os.path.exists(tmp_path):
                with open(tmp_path, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(tmp_path, self.ckpt_path)
            write_s = time.perf_counter() - t0

            self.total_active_s += write_s
            self.total_checkpoint_write_s += write_s
            self.ckpt_sched.record_active_time(write_s)
            self.ckpt_sched.record_checkpoint_write(write_s)
            self.steps_since_ckpt = 0
            self.num_checkpoints += 1
            if self.active_plan is not None:
                next_epoch = (gstep + 1) // max(1, steps_per_epoch)
                self.ckpt_interval_steps = self._recompute_ckpt_interval(next_epoch, steps_per_epoch)

        return {
            "checkpoint_written": should_ckpt,
            "ckpt_interval_steps": self.ckpt_interval_steps,
            "selected_stages": sorted(self.selected_cached),
            "is_spike": is_spike,
            "write_s": write_s,
        }

    def summary(self) -> Dict[str, Any]:
        """Return a structured summary of decisions, cache behavior, and checkpoints."""
        return {
            "selected_stages": sorted(self.selected_cached),
            "decisions": (
                [d.__dict__ for d in self.active_plan.decisions]
                if self.active_plan is not None
                else []
            ),
            "dp_runtime_ms": (
                round(self.active_plan.dp_runtime_ms, 4)
                if self.active_plan is not None
                else 0.0
            ),
            "cache_stats": self.stage_cache.stats(),
            "ckpt_interval_steps": self.ckpt_interval_steps,
            "num_checkpoints": self.num_checkpoints,
            "num_resumes": self.num_resumes,
            "spike_steps_filtered": self.isolator.spike_steps_filtered,
            "total_active_s": round(self.total_active_s, 4),
            "total_checkpoint_write_s": round(self.total_checkpoint_write_s, 4),
            "total_reload_s": round(self.total_reload_s, 4),
        }

    def close(self) -> None:
        """Clear stage cache and remove internally created temporary cache directory."""
        self.stage_cache.clear()
        if self._owns_cache_dir and os.path.isdir(self._cache_dir):
            shutil.rmtree(self._cache_dir, ignore_errors=True)

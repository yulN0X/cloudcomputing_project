"""Discrete-event training simulator with paired failure schedules and exact time accounting."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Callable, Dict, List, Optional, Set, Tuple

from .dynamic_optimizer import DPStageCacheOptimizer, DynamicCheckpointScheduler
from .models import CachePlan, PipelineStage, RunMetrics, StageRuntimeStats, TaskConfig
from .stage_filter import FastStageFilter
from .warmup_isolator import EpochWarmupIsolator


def load_task_configs(raw_tasks: Dict) -> Dict[str, TaskConfig]:
    """Parse tasks.json dictionary into typed TaskConfig objects."""
    out: Dict[str, TaskConfig] = {}
    for task_id, cfg in raw_tasks["tasks"].items():
        stages = [
            PipelineStage(
                name=s["name"],
                category=s["category"],
                mean_ms=float(s["mean_ms"]),
                std_ms=float(s["std_ms"]),
                save_ms=float(s["save_ms"]),
                load_ms=float(s["load_ms"]),
                size_mb=float(s["size_mb"]),
                reusable=bool(s["reusable"]),
                is_model_compute=bool(s.get("is_model_compute", False)),
            )
            for s in cfg["stages"]
        ]
        conn = cfg["epoch_start_connect_ms"]
        out[task_id] = TaskConfig(
            task_id=task_id,
            display_name=cfg["display_name"],
            model_name=cfg["model_name"],
            dataset_citation=cfg["dataset_citation"],
            is_generalization_task=bool(cfg.get("is_generalization_task", False)),
            steps_per_epoch=int(cfg["steps_per_epoch"]),
            epochs=int(cfg["epochs"]),
            step1_connect_mean_ms=float(conn["step1_mean"]),
            step1_connect_std_ms=float(conn["step1_std"]),
            step2_connect_mean_ms=float(conn["step2_mean"]),
            step2_connect_std_ms=float(conn["step2_std"]),
            checkpoint_write_ms=float(cfg["checkpoint_write_ms"]),
            checkpoint_write_std_ms=float(cfg["checkpoint_write_std_ms"]),
            checkpoint_read_ms=float(cfg["checkpoint_read_ms"]),
            checkpoint_read_std_ms=float(cfg["checkpoint_read_std_ms"]),
            cache_budgets_mb={k: float(v) for k, v in cfg["cache_budgets_mb"].items()},
            stages=stages,
        )
    return out


def generate_failure_schedule(
    task_id: str,
    regime: str,
    seed: int,
    mean_interarrival_s: float,
    horizon_s: float = 6000.0,
) -> List[float]:
    """Generate deterministic Poisson failure timestamps shared across policies."""
    key = f"{task_id}:{regime}:{seed}".encode("utf-8")
    digest = int(hashlib.sha256(key).hexdigest()[:16], 16)
    rng = random.Random(digest)
    t = 0.0
    failures: List[float] = []
    while t < horizon_s:
        dt = rng.expovariate(1.0 / mean_interarrival_s)
        t += dt
        if t < horizon_s:
            failures.append(t)
    return failures


def _sample_pos_gauss(rng: random.Random, mean: float, std: float, floor: float = 0.05) -> float:
    return max(floor, rng.gauss(mean, std))


class TrainingSimulator:
    """Simulates multi-epoch ML training under epoch-start connection spikes and failures."""

    CACHE_LOOKUP_OVERHEAD_MS = 1.5

    def __init__(self, hyperparams: Dict) -> None:
        self.hp = hyperparams

    def run(
        self,
        task: TaskConfig,
        policy: str,
        regime_name: str,
        regime_cfg: Dict,
        budget_tier: str,
        seed: int,
        trace_callback: Optional[Callable[[str], None]] = None,
    ) -> Tuple[RunMetrics, Optional[CachePlan]]:
        """Execute one complete simulated training run with exact time conservation."""
        budget_mb = task.cache_budgets_mb[budget_tier]
        rng = random.Random(seed * 1009 + sum(ord(c) for c in task.task_id))
        policy_rng = random.Random(seed * 2027 + sum(ord(c) for c in task.task_id))
        failure_schedule = generate_failure_schedule(
            task_id=task.task_id,
            regime=regime_name,
            seed=seed,
            mean_interarrival_s=float(regime_cfg["mean_interarrival_s"]),
        )
        fail_idx = 0

        # Policy toggles
        use_cache = policy in {
            "naive_cache_all",
            "dynamic_stage_aware",
            "ablation_no_warmup_isolator",
            "ablation_no_fast_filter",
            "ablation_static_ckpt_interval",
        }
        use_warmup_isolator = policy in {
            "dynamic_stage_aware",
            "ablation_no_fast_filter",
            "ablation_static_ckpt_interval",
        }
        use_fast_filter = policy in {
            "dynamic_stage_aware",
            "ablation_no_warmup_isolator",
            "ablation_static_ckpt_interval",
        }
        use_dp_cache = policy in {
            "dynamic_stage_aware",
            "ablation_no_warmup_isolator",
            "ablation_no_fast_filter",
            "ablation_static_ckpt_interval",
        }
        use_dynamic_ckpt = policy in {
            "dynamic_stage_aware",
            "ablation_no_warmup_isolator",
            "ablation_no_fast_filter",
        }

        isolator = EpochWarmupIsolator(
            warmup_steps=int(self.hp["warmup_steps_per_epoch"]),
            mad_kappa=float(self.hp["mad_kappa"]),
        )
        stage_filter = FastStageFilter(
            min_relative_share=float(self.hp["min_relative_stage_share"]),
            min_absolute_ms=float(self.hp["min_absolute_stage_ms"]),
        )
        dp_opt = DPStageCacheOptimizer(knapsack_step_mb=float(self.hp["knapsack_step_mb"]))
        init_restart_s = (
            float(regime_cfg["restart_overhead_ms"])
            + float(regime_cfg["reconnect_on_restart_ratio"]) * task.step1_connect_mean_ms
            + task.checkpoint_read_ms
        ) / 1000.0
        ckpt_sched = DynamicCheckpointScheduler(
            initial_write_cost_s=task.checkpoint_write_ms / 1000.0,
            initial_restart_cost_s=init_restart_s,
            prior_lambda_per_s=float(self.hp["prior_failure_rate_per_s"]),
            prior_weight_s=float(self.hp["prior_weight_s"]),
            ewma_alpha=float(self.hp["ewma_alpha"]),
            min_ckpt_overhead_multiple=float(self.hp["min_ckpt_overhead_multiple"]),
        )

        # Runtime profiling structures
        stage_stats: Dict[str, StageRuntimeStats] = {
            s.name: StageRuntimeStats(name=s.name) for s in task.stages
        }
        last_opt_means: Dict[str, float] = {}
        active_cache_plan: Optional[CachePlan] = None
        selected_cached: Set[str] = set()
        reopt_count = 0
        total_dp_runtime_ms = 0.0

        # Naive cache-all initializes immediately on all reusable stages
        if policy == "naive_cache_all":
            selected_cached = {
                s.name for s in task.stages if s.reusable and not s.is_model_compute
            }

        # Initial checkpoint interval setup
        raw_step_s = sum(s.mean_ms for s in task.stages) / 1000.0
        static_lam = float(self.hp["prior_failure_rate_per_s"])
        static_c_s = task.checkpoint_write_ms / 1000.0
        static_tau_s = max(
            float(self.hp["min_ckpt_overhead_multiple"]) * static_c_s,
            math.sqrt(2.0 * static_c_s / static_lam) - static_c_s,
        )
        static_young_steps = max(
            1, min(task.steps_per_epoch, int(round(static_tau_s / raw_step_s)))
        )

        if policy == "epoch_no_cache":
            ckpt_interval_steps = task.steps_per_epoch
        elif policy in {"static_young_no_cache", "naive_cache_all", "ablation_static_ckpt_interval"}:
            ckpt_interval_steps = static_young_steps
        else:
            ckpt_interval_steps = static_young_steps

        # Exact mutually exclusive time accumulators
        t_wall_s = 0.0
        connect_init_s = 0.0
        steady_compute_s = 0.0
        cache_io_s = 0.0
        checkpoint_write_s = 0.0
        recovery_replay_s = 0.0

        # Provisional buffers since last committed checkpoint (rolled back on failure)
        since_ckpt_connect_s = 0.0
        since_ckpt_compute_s = 0.0
        since_ckpt_cache_s = 0.0
        last_ckpt_step = 0
        steps_since_ckpt = 0
        num_checkpoints = 0
        num_failures = 0
        post_restart_flag = False
        populated_stages: Set[str] = set()

        total_steps = task.epochs * task.steps_per_epoch
        global_step = 0
        profile_warmup = int(self.hp["profile_warmup_steps"])

        while global_step < total_steps:
            epoch_idx = global_step // task.steps_per_epoch
            step_in_epoch = global_step % task.steps_per_epoch

            # Simulate epoch-start cloud storage / worker connection spike
            conn_ms = 0.0
            if step_in_epoch == 0:
                conn_ms = _sample_pos_gauss(
                    rng, task.step1_connect_mean_ms, task.step1_connect_std_ms, floor=100.0
                )
            elif step_in_epoch == 1:
                conn_ms = _sample_pos_gauss(
                    rng, task.step2_connect_mean_ms, task.step2_connect_std_ms, floor=20.0
                )

            # Calculate budget hit ratio for naive_cache_all under LRU scan pressure when over budget
            naive_total_mb = sum(
                s.size_mb for s in task.stages if s.name in selected_cached
            )
            if naive_total_mb > budget_mb and naive_total_mb > 0.0:
                overflow_ratio = (naive_total_mb - budget_mb) / naive_total_mb
                naive_hit_prob = max(0.0, 1.0 - 2.5 * overflow_ratio)
            else:
                naive_hit_prob = 1.0

            step_compute_ms = 0.0
            step_cache_ms = 0.0
            observed_stage_ms: Dict[str, float] = {}

            for idx, stage in enumerate(task.stages):
                base_ms = _sample_pos_gauss(rng, stage.mean_ms, stage.std_ms)
                # Connection latency manifests on the first stage (data handshake)
                stage_conn_ms = conn_ms if idx == 0 else 0.0

                if use_cache and stage.name in selected_cached:
                    if stage.name not in populated_stages or epoch_idx == 0:
                        # First-pass materialization into cache
                        step_compute_ms += base_ms
                        step_cache_ms += stage.save_ms
                        observed_stage_ms[stage.name] = base_ms + stage_conn_ms
                    else:
                        # Reuse check (naive_cache_all suffers eviction misses when over budget)
                        if policy == "naive_cache_all" and policy_rng.random() > naive_hit_prob:
                            step_compute_ms += base_ms
                            step_cache_ms += stage.save_ms
                        else:
                            step_cache_ms += stage.load_ms + self.CACHE_LOOKUP_OVERHEAD_MS
                        observed_stage_ms[stage.name] = base_ms + stage_conn_ms
                else:
                    step_compute_ms += base_ms
                    observed_stage_ms[stage.name] = base_ms + stage_conn_ms

            step_total_ms = conn_ms + step_compute_ms + step_cache_ms
            step_dt_s = step_total_ms / 1000.0

            # Check if a failure occurs during this step
            if fail_idx < len(failure_schedule) and (t_wall_s + step_dt_s) >= failure_schedule[fail_idx]:
                fail_t = failure_schedule[fail_idx]
                fail_idx += 1
                num_failures += 1

                partial_elapsed_s = max(0.0, fail_t - t_wall_s)
                wasted_s = (
                    since_ckpt_connect_s
                    + since_ckpt_compute_s
                    + since_ckpt_cache_s
                    + partial_elapsed_s
                )
                connect_init_s -= since_ckpt_connect_s
                steady_compute_s -= since_ckpt_compute_s
                cache_io_s -= since_ckpt_cache_s

                since_ckpt_connect_s = 0.0
                since_ckpt_compute_s = 0.0
                since_ckpt_cache_s = 0.0

                restart_ms = float(regime_cfg["restart_overhead_ms"]) + (
                    float(regime_cfg["reconnect_on_restart_ratio"])
                    * _sample_pos_gauss(
                        rng, task.step1_connect_mean_ms, task.step1_connect_std_ms, floor=80.0
                    )
                )
                ckpt_load_ms = (
                    _sample_pos_gauss(rng, task.checkpoint_read_ms, task.checkpoint_read_std_ms)
                    if last_ckpt_step > 0
                    else 0.0
                )
                recovery_cost_s = wasted_s + (restart_ms + ckpt_load_ms) / 1000.0
                recovery_replay_s += recovery_cost_s
                t_wall_s = fail_t + (restart_ms + ckpt_load_ms) / 1000.0
                while fail_idx < len(failure_schedule) and failure_schedule[fail_idx] <= t_wall_s:
                    fail_idx += 1

                ckpt_sched.record_active_time(partial_elapsed_s)
                ckpt_sched.record_failure()
                ckpt_sched.record_recovery((restart_ms + ckpt_load_ms) / 1000.0)
                global_step = last_ckpt_step
                steps_since_ckpt = 0
                post_restart_flag = True

                # Recompute checkpoint interval on failure if dynamic scheduling is enabled
                if use_dynamic_ckpt and last_opt_means:
                    cur_epoch = global_step // task.steps_per_epoch
                    eff_ms, raw_ms = _effective_and_raw_ms(
                        task.stages,
                        last_opt_means,
                        selected_cached,
                        self.CACHE_LOOKUP_OVERHEAD_MS,
                        is_cold_epoch=(cur_epoch == 0),
                    )
                    ckpt_interval_steps, _, _ = ckpt_sched.compute_step_interval(
                        eff_ms / 1000.0, raw_ms / 1000.0, task.steps_per_epoch
                    )
                if trace_callback is not None and num_failures <= 2:
                    trace_callback(
                        f"  [Failure #{num_failures}] t={fail_t:.2f}s | rollback -> step {last_ckpt_step} | "
                        f"restart+load={(restart_ms + ckpt_load_ms)/1000.0:.2f}s | "
                        f"Layer-3B lambda_hat={ckpt_sched.failure_rate_per_s():.4f}/s -> k*={ckpt_interval_steps} steps"
                    )
                continue

            # Step succeeded without interruption
            t_wall_s += step_dt_s
            conn_s = conn_ms / 1000.0
            comp_s = step_compute_ms / 1000.0
            cio_s = step_cache_ms / 1000.0

            connect_init_s += conn_s
            steady_compute_s += comp_s
            cache_io_s += cio_s

            since_ckpt_connect_s += conn_s
            since_ckpt_compute_s += comp_s
            since_ckpt_cache_s += cio_s

            if use_cache and epoch_idx == 0:
                for st_name in selected_cached:
                    populated_stages.add(st_name)

            # Layer 1: Warm-up & connection spike isolation
            if use_warmup_isolator:
                is_spike, _ = isolator.observe_step(
                    step_in_epoch=step_in_epoch,
                    total_step_ms=step_total_ms,
                    is_post_restart=post_restart_flag,
                )
            else:
                # Without isolator, all observations pollute stage stats
                is_spike = False

            post_restart_flag = False

            if not is_spike:
                ckpt_sched.record_active_time(step_dt_s)
                for st_name, obs_ms in observed_stage_ms.items():
                    stage_stats[st_name].update(obs_ms, global_step)
            else:
                ckpt_sched.record_active_time(step_dt_s)
                if trace_callback is not None and epoch_idx == 0 and step_in_epoch in (0, 1):
                    trace_callback(
                        f"  [Layer 1] Epoch {epoch_idx} Step {step_in_epoch}: "
                        f"step={step_total_ms:.1f}ms (connect={conn_ms:.1f}ms) -> DIKARANTINA (spike awal epoch)"
                    )

            # Trigger Layer 2 + Layer 3A optimization after warmup or on epoch start / drift
            have_min_profile = all(
                len(stage_stats[s.name].samples_ms) >= profile_warmup for s in task.stages
            )
            if use_dp_cache and have_min_profile:
                current_means = {s.name: stage_stats[s.name].mean_ms for s in task.stages}
                should_opt = active_cache_plan is None or step_in_epoch == 2
                if not should_opt and last_opt_means:
                    max_drift = max(
                        abs(current_means[k] - last_opt_means[k])
                        / max(last_opt_means[k], 1.0)
                        for k in current_means
                    )
                    if max_drift > float(self.hp["drift_reopt_threshold"]):
                        should_opt = True

                if should_opt:
                    remaining_epochs = max(1, task.epochs - epoch_idx - 1)
                    if use_fast_filter:
                        candidates, decisions = stage_filter.filter_stages(
                            stages=task.stages,
                            profiled_means_ms=current_means,
                            remaining_reuses=remaining_epochs,
                            cache_budget_mb=budget_mb,
                        )
                    else:
                        # Ablation without fast filter: pass every reusable non-compute stage
                        candidates = []
                        decisions = []
                        for s in task.stages:
                            mu_i = current_means[s.name]
                            benefit = remaining_epochs * (mu_i - s.load_ms) - s.save_ms
                            if s.reusable and not s.is_model_compute and s.size_mb <= budget_mb and benefit > 0:
                                candidates.append((s, benefit))
                    plan = dp_opt.optimize(candidates, decisions, budget_mb)
                    active_cache_plan = plan
                    selected_cached = set(plan.selected_stages)
                    last_opt_means = dict(current_means)
                    reopt_count += 1
                    total_dp_runtime_ms += plan.dp_runtime_ms

                    if use_dynamic_ckpt:
                        eff_ms, raw_ms = _effective_and_raw_ms(
                            task.stages,
                            current_means,
                            selected_cached,
                            self.CACHE_LOOKUP_OVERHEAD_MS,
                            is_cold_epoch=(epoch_idx == 0),
                        )
                        ckpt_interval_steps, _, _ = ckpt_sched.compute_step_interval(
                            eff_ms / 1000.0, raw_ms / 1000.0, task.steps_per_epoch
                        )
                    elif policy == "ablation_static_ckpt_interval":
                        ckpt_interval_steps = static_young_steps

                    if trace_callback is not None and reopt_count == 1:
                        rejected_short = [
                            f"{d.stage_name}({d.profiled_mean_ms:.1f}ms:{d.reason})"
                            for d in decisions
                            if not d.accepted
                        ]
                        trace_callback(
                            f"  [Layer 2] Fast-Filter ditolak: {', '.join(rejected_short)}"
                        )
                        trace_callback(
                            f"  [Layer 3A] 0-1 Knapsack DP pilih={plan.selected_stages} "
                            f"({plan.used_budget_mb:.0f}/{plan.total_budget_mb:.0f} MB, DP={plan.dp_runtime_ms:.4f}ms)"
                        )
                        trace_callback(
                            f"  [Layer 3B] Interval checkpoint awal (epoch 0): k*={ckpt_interval_steps} steps"
                        )

            global_step += 1
            steps_since_ckpt += 1

            # Checkpointing boundary (at interval or end of epoch / run)
            is_epoch_end = (global_step % task.steps_per_epoch) == 0
            should_ckpt = (
                (steps_since_ckpt >= ckpt_interval_steps)
                or (policy == "epoch_no_cache" and is_epoch_end)
                or (global_step == total_steps)
            )
            if should_ckpt:
                write_ms = _sample_pos_gauss(
                    rng, task.checkpoint_write_ms, task.checkpoint_write_std_ms
                )
                write_s = write_ms / 1000.0
                if (
                    fail_idx < len(failure_schedule)
                    and (t_wall_s + write_s) >= failure_schedule[fail_idx]
                ):
                    fail_t = failure_schedule[fail_idx]
                    fail_idx += 1
                    num_failures += 1
                    partial_ckpt_s = max(0.0, fail_t - t_wall_s)
                    wasted_s = (
                        since_ckpt_connect_s
                        + since_ckpt_compute_s
                        + since_ckpt_cache_s
                        + partial_ckpt_s
                    )
                    connect_init_s -= since_ckpt_connect_s
                    steady_compute_s -= since_ckpt_compute_s
                    cache_io_s -= since_ckpt_cache_s
                    since_ckpt_connect_s = 0.0
                    since_ckpt_compute_s = 0.0
                    since_ckpt_cache_s = 0.0

                    restart_ms = float(regime_cfg["restart_overhead_ms"]) + (
                        float(regime_cfg["reconnect_on_restart_ratio"])
                        * _sample_pos_gauss(
                            rng, task.step1_connect_mean_ms, task.step1_connect_std_ms, floor=80.0
                        )
                    )
                    ckpt_load_ms = (
                        _sample_pos_gauss(rng, task.checkpoint_read_ms, task.checkpoint_read_std_ms)
                        if last_ckpt_step > 0
                        else 0.0
                    )
                    recovery_replay_s += wasted_s + (restart_ms + ckpt_load_ms) / 1000.0
                    t_wall_s = fail_t + (restart_ms + ckpt_load_ms) / 1000.0
                    while fail_idx < len(failure_schedule) and failure_schedule[fail_idx] <= t_wall_s:
                        fail_idx += 1

                    ckpt_sched.record_active_time(partial_ckpt_s)
                    ckpt_sched.record_failure()
                    ckpt_sched.record_recovery((restart_ms + ckpt_load_ms) / 1000.0)
                    global_step = last_ckpt_step
                    steps_since_ckpt = 0
                    post_restart_flag = True
                    continue

                t_wall_s += write_s
                checkpoint_write_s += write_s
                ckpt_sched.record_active_time(write_s)
                ckpt_sched.record_checkpoint_write(write_s)
                last_ckpt_step = global_step
                steps_since_ckpt = 0
                since_ckpt_connect_s = 0.0
                since_ckpt_compute_s = 0.0
                since_ckpt_cache_s = 0.0
                num_checkpoints += 1

                if use_dynamic_ckpt and last_opt_means:
                    next_epoch = min(task.epochs - 1, global_step // task.steps_per_epoch)
                    eff_ms, raw_ms = _effective_and_raw_ms(
                        task.stages,
                        last_opt_means,
                        selected_cached,
                        self.CACHE_LOOKUP_OVERHEAD_MS,
                        is_cold_epoch=(next_epoch == 0),
                    )
                    ckpt_interval_steps, _, _ = ckpt_sched.compute_step_interval(
                        eff_ms / 1000.0, raw_ms / 1000.0, task.steps_per_epoch
                    )
                if trace_callback is not None and num_checkpoints <= 2:
                    trace_callback(
                        f"  [Checkpoint #{num_checkpoints}] step={global_step} | write={write_s:.2f}s | next k*={ckpt_interval_steps} steps"
                    )

        # Collect final stage decisions
        cached_list = sorted(selected_cached)
        skipped_short = [
            s.name
            for s in task.stages
            if s.reusable
            and not s.is_model_compute
            and s.name not in selected_cached
            and s.mean_ms < float(self.hp["min_absolute_stage_ms"])
        ]
        cache_used_mb = sum(
            s.size_mb for s in task.stages if s.name in selected_cached
        )
        if policy == "naive_cache_all":
            cache_used_mb = min(budget_mb, cache_used_mb)

        metrics = RunMetrics(
            task_id=task.task_id,
            policy=policy,
            regime=regime_name,
            budget_tier=budget_tier,
            seed=seed,
            total_steps=total_steps,
            epochs=task.epochs,
            connect_init_s=round(connect_init_s, 4),
            steady_compute_s=round(steady_compute_s, 4),
            cache_io_s=round(cache_io_s, 4),
            checkpoint_write_s=round(checkpoint_write_s, 4),
            recovery_replay_s=round(recovery_replay_s, 4),
            total_completion_s=round(t_wall_s, 4),
            num_checkpoints=num_checkpoints,
            num_failures=num_failures,
            final_ckpt_interval_steps=ckpt_interval_steps,
            cache_used_mb=round(cache_used_mb, 2),
            cache_budget_mb=round(budget_mb, 2),
            cached_stages=cached_list,
            skipped_short_stages=skipped_short,
            spike_steps_filtered=isolator.spike_steps_filtered,
            dp_runtime_ms=round(total_dp_runtime_ms, 4),
            reopt_count=reopt_count,
        )
        if trace_callback is not None:
            trace_callback(
                f"  [Selesai] Total={metrics.total_completion_s:.2f}s | Connect={metrics.connect_init_s:.2f}s | "
                f"Compute={metrics.steady_compute_s:.2f}s | CacheIO={metrics.cache_io_s:.2f}s | "
                f"CkptWrite={metrics.checkpoint_write_s:.2f}s | Recovery={metrics.recovery_replay_s:.2f}s"
            )
        return metrics, active_cache_plan


def _effective_and_raw_ms(
    stages: List[PipelineStage],
    profiled_means: Dict[str, float],
    selected_cached: Set[str],
    lookup_overhead_ms: float,
    is_cold_epoch: bool = False,
) -> Tuple[float, float]:
    """Compute steady-state effective step duration and raw uncached step duration."""
    raw_ms = 0.0
    eff_ms = 0.0
    for s in stages:
        mu = profiled_means.get(s.name, s.mean_ms)
        raw_ms += mu
        if s.name in selected_cached:
            if is_cold_epoch:
                eff_ms += mu + s.save_ms
            else:
                eff_ms += s.load_ms + lookup_overhead_ms
        else:
            eff_ms += mu
    return eff_ms, raw_ms

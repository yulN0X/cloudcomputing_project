"""CLI runner executing full experiment matrix and exporting CSV, JSON, and LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from statistics import mean, stdev
from typing import Dict, List

from .baselines import POLICY_LABELS, run_policy
from .models import RunMetrics
from .simulator import TrainingSimulator, load_task_configs


def _mean_std(vals: List[float]) -> Dict[str, float]:
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 3), "std": round(s, 3)}


def _log(msg: str, verbose: bool = True) -> None:
    if verbose:
        print(msg, flush=True)


def run_simulation_suite(
    project_root: str, verbose: bool = True, walkthrough: bool = True
) -> None:
    """Execute all tasks, policies, failure regimes, budget tiers, and ablations."""
    cfg_dir = os.path.join(project_root, "configs")
    res_dir = os.path.join(project_root, "results")
    os.makedirs(res_dir, exist_ok=True)

    with open(os.path.join(cfg_dir, "tasks.json"), "r", encoding="utf-8") as f:
        raw_tasks = json.load(f)
    with open(os.path.join(cfg_dir, "experiment_matrix.json"), "r", encoding="utf-8") as f:
        matrix = json.load(f)

    tasks = load_task_configs(raw_tasks)
    seeds: List[int] = [int(x) for x in matrix["seeds"]]
    default_budget: str = matrix["default_budget_tier"]
    budget_tiers: List[str] = matrix["budget_tiers"]
    regimes: Dict = matrix["failure_regimes"]
    policies: List[str] = matrix["policies"]
    ablations: List[str] = matrix["ablations"]

    sim = TrainingSimulator(matrix["engine_hyperparameters"])

    raw_rows: List[RunMetrics] = []
    ablation_rows: List[RunMetrics] = []
    budget_rows: List[RunMetrics] = []
    stage_decision_snapshot: Dict[str, Dict] = {}

    if verbose and walkthrough:
        _log("=" * 78, verbose)
        _log("TAHAP 0: LIVE WALKTHROUGH (1 Run Contoh: audio_transcription | high_preemption | seed=11)", verbose)
        _log("=" * 78, verbose)
        demo_task = tasks["audio_transcription"]
        run_policy(
            sim,
            demo_task,
            "dynamic_stage_aware",
            "high_preemption",
            regimes["high_preemption"],
            default_budget,
            seeds[0],
            trace_callback=lambda line: _log(line, verbose),
        )
        _log("", verbose)

    _log("=" * 78, verbose)
    _log(
        f"TAHAP 1 & 2: EKSPERIMEN UTAMA ({len(tasks)} Task x {len(regimes)} Rezim x {len(policies)} Kebijakan x {len(seeds)} Seeds = {len(tasks)*len(regimes)*len(policies)*len(seeds)} Run)",
        verbose,
    )
    _log("=" * 78, verbose)

    # 1. Primary comparison across all 4 tasks x 4 policies x 2 regimes x 10 seeds (medium budget)
    for t_idx, (task_id, task) in enumerate(tasks.items(), start=1):
        _log(f"\n[{t_idx}/{len(tasks)}] Task: {task.display_name}", verbose)
        task_primary_rows: List[RunMetrics] = []
        for regime_name, regime_cfg in regimes.items():
            for policy in policies:
                for seed in seeds:
                    m, plan = run_policy(
                        sim, task, policy, regime_name, regime_cfg, default_budget, seed
                    )
                    raw_rows.append(m)
                    task_primary_rows.append(m)
                    if (
                        policy == "dynamic_stage_aware"
                        and regime_name == "moderate"
                        and seed == seeds[0]
                        and plan is not None
                    ):
                        stage_decision_snapshot[task_id] = {
                            "display_name": task.display_name,
                            "budget_mb": task.cache_budgets_mb[default_budget],
                            "used_budget_mb": plan.used_budget_mb,
                            "dp_runtime_ms": round(plan.dp_runtime_ms, 4),
                            "selected_stages": plan.selected_stages,
                            "decisions": [
                                {
                                    "stage_name": d.stage_name,
                                    "accepted_layer2": d.accepted,
                                    "selected_dp": d.stage_name in plan.selected_stages,
                                    "reason": (
                                        "selected_dp"
                                        if d.stage_name in plan.selected_stages
                                        else plan.rejected_stages.get(d.stage_name, d.reason)
                                    ),
                                    "profiled_mean_ms": round(d.profiled_mean_ms, 2),
                                    "predicted_benefit_ms": round(d.predicted_benefit_ms, 2),
                                    "size_mb": d.size_mb,
                                }
                                for d in plan.decisions
                            ],
                        }
        if verbose and task_id in stage_decision_snapshot:
            snap = stage_decision_snapshot[task_id]
            dyn_mod_spikes = mean(
                [
                    r.spike_steps_filtered
                    for r in task_primary_rows
                    if r.regime == "moderate" and r.policy == "dynamic_stage_aware"
                ]
            )
            _log(
                f"  -> Layer 1-3 Keputusan Cache (Budget={snap['used_budget_mb']:.0f}/{snap['budget_mb']:.0f} MB, "
                f"DP={snap['dp_runtime_ms']:.4f}ms, Spike Dikarantina={dyn_mod_spikes:.1f} step):",
                verbose,
            )
            for dec in snap["decisions"]:
                tag = "CACHED (DP)" if dec["selected_dp"] else f"SKIP ({dec['reason']})"
                _log(
                    f"     - {dec['stage_name']:<26s} | mean={dec['profiled_mean_ms']:6.2f}ms | "
                    f"size={dec['size_mb']:5.1f}MB | net={dec['predicted_benefit_ms']:+7.2f}ms | {tag}",
                    verbose,
                )
            _log("  -> Perbandingan 4 Kebijakan (Mean +/- Std detik):", verbose)
            for regime_name in regimes:
                row_parts = []
                vals = {}
                for pol in policies:
                    sub = [
                        r for r in task_primary_rows
                        if r.regime == regime_name and r.policy == pol
                    ]
                    ms = _mean_std([x.total_completion_s for x in sub])
                    vals[pol] = ms["mean"]
                    k_avg = mean([x.final_ckpt_interval_steps for x in sub])
                    short_pol = {
                        "epoch_no_cache": "Epoch",
                        "static_young_no_cache": "Young",
                        "naive_cache_all": "Naive",
                        "dynamic_stage_aware": "Dynamic",
                    }[pol]
                    row_parts.append(f"{short_pol}={ms['mean']:.1f}+/-{ms['std']:.1f}(k={k_avg:.0f})")
                sav_ep = 100.0 * (vals["epoch_no_cache"] - vals["dynamic_stage_aware"]) / vals["epoch_no_cache"]
                sav_nv = 100.0 * (vals["naive_cache_all"] - vals["dynamic_stage_aware"]) / vals["naive_cache_all"]
                _log(
                    f"     [{regime_name:<15s}] " + " | ".join(row_parts)
                    + f" | Hemat: {sav_ep:.1f}% vs Epoch, {sav_nv:.1f}% vs Naive",
                    verbose,
                )

    _log("\n" + "=" * 78, verbose)
    _log(
        f"TAHAP 3: STUDI ABLASI HIGH PREEMPTION ({len(tasks)*(1+len(ablations))*len(seeds)} Run)",
        verbose,
    )
    _log("=" * 78, verbose)

    # 2. Ablation study under high_preemption regime across all 4 tasks x 10 seeds
    for task_id, task in tasks.items():
        task_abl_rows: List[RunMetrics] = []
        for pol in ["dynamic_stage_aware"] + ablations:
            for seed in seeds:
                m, _ = run_policy(
                    sim,
                    task,
                    pol,
                    "high_preemption",
                    regimes["high_preemption"],
                    default_budget,
                    seed,
                )
                ablation_rows.append(m)
                task_abl_rows.append(m)
        if verbose:
            base_vals = [
                r.total_completion_s for r in task_abl_rows if r.policy == "dynamic_stage_aware"
            ]
            base_mean = _mean_std(base_vals)["mean"]
            parts = []
            for pol in ["dynamic_stage_aware"] + ablations:
                sub = [r.total_completion_s for r in task_abl_rows if r.policy == pol]
                ms = _mean_std(sub)
                delta = ms["mean"] - base_mean
                label = {
                    "dynamic_stage_aware": "Full",
                    "ablation_no_warmup_isolator": "NoWarmup",
                    "ablation_no_fast_filter": "NoFilter",
                    "ablation_static_ckpt_interval": "StaticCkpt",
                }[pol]
                parts.append(f"{label}={ms['mean']:.1f}({delta:+.1f}s)")
            _log(f"  {task_id:<24s}: " + " | ".join(parts), verbose)

    _log("\n" + "=" * 78, verbose)
    _log(
        f"TAHAP 4: SENSITIVITAS KAPASITAS CACHE ({len(tasks)*len(budget_tiers)*2*len(seeds)} Run)",
        verbose,
    )
    _log("=" * 78, verbose)

    # 3. Budget sensitivity sweep across tight, medium, generous under moderate regime
    for task_id, task in tasks.items():
        task_bud_rows: List[RunMetrics] = []
        for tier in budget_tiers:
            for pol in ["naive_cache_all", "dynamic_stage_aware"]:
                for seed in seeds:
                    m, _ = run_policy(
                        sim, task, pol, "moderate", regimes["moderate"], tier, seed
                    )
                    budget_rows.append(m)
                    task_bud_rows.append(m)
        if verbose:
            _log(f"  [{task_id}]", verbose)
            for tier in budget_tiers:
                nv = [
                    r for r in task_bud_rows
                    if r.budget_tier == tier and r.policy == "naive_cache_all"
                ]
                dy = [
                    r for r in task_bud_rows
                    if r.budget_tier == tier and r.policy == "dynamic_stage_aware"
                ]
                nv_ms = _mean_std([x.total_completion_s for x in nv])
                dy_ms = _mean_std([x.total_completion_s for x in dy])
                _log(
                    f"    - {tier:<8s} (B={dy[0].cache_budget_mb:5.0f}MB): "
                    f"Naive={nv_ms['mean']:6.1f}s | Dynamic={dy_ms['mean']:6.1f}s "
                    f"(used={dy[0].cache_used_mb:.0f}MB, cached={dy[0].cached_stages})",
                    verbose,
                )

    _write_csv(os.path.join(res_dir, "raw_runs.csv"), raw_rows)
    _write_csv(os.path.join(res_dir, "ablation_results.csv"), ablation_rows)
    _write_csv(os.path.join(res_dir, "budget_sensitivity.csv"), budget_rows)

    with open(os.path.join(res_dir, "stage_decisions.json"), "w", encoding="utf-8") as f:
        json.dump(stage_decision_snapshot, f, indent=2)

    summary = _build_summary(raw_rows, ablation_rows, budget_rows, tasks)
    with open(os.path.join(res_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _write_latex_tables(os.path.join(res_dir, "latex_tables.tex"), summary, stage_decision_snapshot, tasks)
    _log("\n" + "=" * 78, verbose)
    print(f"[simulate] Completed {len(raw_rows)} primary + {len(ablation_rows)} ablation + {len(budget_rows)} budget runs.", flush=True)
    print(f"[simulate] Outputs written to {res_dir}", flush=True)
    _log("[simulate] Lanjut verifikasi dengan: python3 src/verify_engine.py", verbose)


def _write_csv(path: str, rows: List[RunMetrics]) -> None:
    if not rows:
        return
    fields = [
        "task_id",
        "policy",
        "regime",
        "budget_tier",
        "seed",
        "total_steps",
        "epochs",
        "connect_init_s",
        "steady_compute_s",
        "cache_io_s",
        "checkpoint_write_s",
        "recovery_replay_s",
        "total_completion_s",
        "num_checkpoints",
        "num_failures",
        "final_ckpt_interval_steps",
        "cache_used_mb",
        "cache_budget_mb",
        "cached_stages",
        "skipped_short_stages",
        "spike_steps_filtered",
        "dp_runtime_ms",
        "reopt_count",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            d = r.__dict__.copy()
            d["cached_stages"] = "|".join(r.cached_stages)
            d["skipped_short_stages"] = "|".join(r.skipped_short_stages)
            writer.writerow(d)


def _build_summary(
    raw_rows: List[RunMetrics],
    ablation_rows: List[RunMetrics],
    budget_rows: List[RunMetrics],
    tasks: Dict,
) -> Dict:
    grouped: Dict = defaultdict(list)
    for r in raw_rows:
        grouped[(r.regime, r.task_id, r.policy)].append(r)

    primary_summary: Dict = {}
    for (regime, task_id, policy), items in grouped.items():
        primary_summary.setdefault(regime, {}).setdefault(task_id, {})[policy] = {
            "total_completion_s": _mean_std([x.total_completion_s for x in items]),
            "connect_init_s": _mean_std([x.connect_init_s for x in items]),
            "steady_compute_s": _mean_std([x.steady_compute_s for x in items]),
            "cache_io_s": _mean_std([x.cache_io_s for x in items]),
            "checkpoint_write_s": _mean_std([x.checkpoint_write_s for x in items]),
            "recovery_replay_s": _mean_std([x.recovery_replay_s for x in items]),
            "num_checkpoints": _mean_std([float(x.num_checkpoints) for x in items]),
            "num_failures": _mean_std([float(x.num_failures) for x in items]),
            "final_ckpt_interval_steps": _mean_std([float(x.final_ckpt_interval_steps) for x in items]),
            "cache_used_mb": items[0].cache_used_mb,
            "cache_budget_mb": items[0].cache_budget_mb,
            "cached_stages": items[0].cached_stages,
        }

    # Speedups vs baselines
    for regime, tmap in primary_summary.items():
        for task_id, pmap in tmap.items():
            dyn = pmap["dynamic_stage_aware"]["total_completion_s"]["mean"]
            ep = pmap["epoch_no_cache"]["total_completion_s"]["mean"]
            sy = pmap["static_young_no_cache"]["total_completion_s"]["mean"]
            nc = pmap["naive_cache_all"]["total_completion_s"]["mean"]
            pmap["dynamic_stage_aware"]["reduction_vs_epoch_pct"] = round(100.0 * (ep - dyn) / ep, 2)
            pmap["dynamic_stage_aware"]["reduction_vs_static_young_pct"] = round(100.0 * (sy - dyn) / sy, 2)
            pmap["dynamic_stage_aware"]["reduction_vs_naive_cache_pct"] = round(100.0 * (nc - dyn) / nc, 2)

    abl_grouped: Dict = defaultdict(list)
    for r in ablation_rows:
        abl_grouped[(r.task_id, r.policy)].append(r)

    ablation_summary: Dict = {}
    for (task_id, policy), items in abl_grouped.items():
        ablation_summary.setdefault(task_id, {})[policy] = {
            "total_completion_s": _mean_std([x.total_completion_s for x in items]),
            "recovery_replay_s": _mean_std([x.recovery_replay_s for x in items]),
            "checkpoint_write_s": _mean_std([x.checkpoint_write_s for x in items]),
            "cache_io_s": _mean_std([x.cache_io_s for x in items]),
        }

    bud_grouped: Dict = defaultdict(list)
    for r in budget_rows:
        bud_grouped[(r.task_id, r.budget_tier, r.policy)].append(r)

    budget_summary: Dict = {}
    for (task_id, tier, policy), items in bud_grouped.items():
        budget_summary.setdefault(task_id, {}).setdefault(tier, {})[policy] = {
            "total_completion_s": _mean_std([x.total_completion_s for x in items]),
            "cache_used_mb": items[0].cache_used_mb,
            "cache_budget_mb": items[0].cache_budget_mb,
            "cached_stages": items[0].cached_stages,
        }

    return {
        "tasks": {k: v.display_name for k, v in tasks.items()},
        "primary": primary_summary,
        "ablation_high_preemption": ablation_summary,
        "budget_sensitivity_moderate": budget_summary,
    }


def _write_latex_tables(path: str, summary: Dict, decisions: Dict, tasks: Dict) -> None:
    lines: List[str] = ["% Auto-generated by src/run_experiments.py --mode simulate\n"]
    lines.append("% Primary Table Summary (Moderate and High Preemption)\n")
    for regime in ["moderate", "high_preemption"]:
        lines.append(f"% Regime: {regime}\n")
        for tid in tasks:
            pmap = summary["primary"][regime][tid]
            row_vals = []
            for pol in ["epoch_no_cache", "static_young_no_cache", "naive_cache_all", "dynamic_stage_aware"]:
                m = pmap[pol]["total_completion_s"]["mean"]
                s = pmap[pol]["total_completion_s"]["std"]
                row_vals.append(f"{m:.1f} $\\pm$ {s:.1f}")
            lines.append(f"% {tid}: " + " | ".join(row_vals) + "\n")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run task-agnostic selective caching and dynamic checkpointing experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "kaggle", "demo"],
        default="simulate",
        help="Execution mode: 'simulate' (720-run matrix), 'demo' (custom wrapper demo), or 'kaggle' (CLI pointer).",
    )
    parser.add_argument("--task", default="all", help="Task filter (for --mode kaggle reference).")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live stage-by-stage terminal output and print only the final summary.",
    )
    parser.add_argument(
        "--no-walkthrough",
        action="store_true",
        help="Skip the single-run Layer 1-3 live walkthrough before batch runs.",
    )
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.mode == "simulate":
        run_simulation_suite(
            project_root,
            verbose=not args.quiet,
            walkthrough=not args.no_walkthrough,
        )
    elif args.mode == "demo":
        import subprocess
        import sys

        demo_path = os.path.join(project_root, "examples", "custom_pipeline_demo.py")
        subprocess.run([sys.executable, demo_path], check=True)
    else:
        print(
            "For real PyTorch GPU execution on the 4 multi-GB benchmarks, run:\n"
            "  python3 -m src.kaggle_benchmark --task <object_detection|semantic_segmentation|audio_transcription|video_classification>\n"
            "Or try the standalone custom-pipeline wrapper demo locally:\n"
            "  python3 examples/custom_pipeline_demo.py"
        )


if __name__ == "__main__":
    main()

"""Standalone custom-pipeline demo for AdaptiveTrainingRuntime (zero external packages).

Demonstrates a 5th completely custom domain (Clinical Sensor / Tabular Feature Extraction)
using the unmodified 3-layer optimization engine via the public AdaptiveTrainingRuntime API:
  1. parse_patient_id          (lightweight metadata, ~0.05 ms -> rejected by Layer 2)
  2. extract_spectral_features (heavy deterministic DSP, ~14 ms -> selected by Layer 3A DP)
  3. random_noise_augment      (stochastic augmentation, reusable=False -> skipped by Layer 2)

Runs locally in ~2 seconds with zero GPU/PyTorch requirements, including a simulated
preemption crash and automatic checkpoint resume via runtime.resume_if_exists().
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.adaptive_runtime import AdaptiveTrainingRuntime


def parse_patient_id(sample_id: int) -> dict:
    """Lightweight metadata lookup (~0.05 ms): should NEVER be cached."""
    return {"patient_id": f"PT-{sample_id:04d}", "cohort": sample_id % 3}


def extract_spectral_features(sample_id: int, ctx: dict) -> list[float]:
    """Expensive deterministic feature extraction (~14 ms/sample): prime DP cache target."""
    # Real deterministic CPU math simulating multi-band spectral transforms
    acc = []
    base = (sample_id + 1) * 0.13
    for band in range(32):
        val = 0.0
        for k in range(350):
            val += math.sin(base * (k + 1) * 0.01 + band * 0.25) * math.cos(k * 0.02)
        acc.append(round(val / 350.0, 6))
    time.sleep(0.012)  # Deterministic I/O + DSP latency
    return acc


def random_noise_augment(sample_id: int, ctx: dict) -> list[float]:
    """Stochastic per-epoch augmentation (reusable=False): must NEVER be cached."""
    feats = ctx["extract_spectral_features"]
    return [v + random.uniform(-0.02, 0.02) for v in feats]


def save_json_checkpoint(path: str, meta: dict) -> None:
    """Persist model state + metadata to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_json_checkpoint(path: str) -> dict:
    """Load persisted state from disk after simulated cloud preemption."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    random.seed(42)
    dataset_size = 24
    batch_size = 2
    total_epochs = 3
    steps_per_epoch = dataset_size // batch_size
    total_steps = total_epochs * steps_per_epoch

    with tempfile.TemporaryDirectory(prefix="custom_demo_") as tmpdir:
        ckpt_path = os.path.join(tmpdir, "clinical_sensor_ckpt.json")
        cache_dir = os.path.join(tmpdir, "stage_cache")

        with AdaptiveTrainingRuntime(
            cache_budget_mb=16.0,
            cache_tier="disk",
            cache_dir=cache_dir,
            ckpt_path=ckpt_path,
            expected_mtbf_s=12.0,
            warmup_steps=2,
            min_relative_share=0.06,
            min_absolute_ms=8.0,
            profile_warmup_steps=4,
            initial_write_cost_s=0.05,
            initial_restart_cost_s=0.10,
        ) as rt:
            (
                rt.register_stage(
                    "parse_patient_id",
                    parse_patient_id,
                    reusable=True,
                    required_by_model=False,
                )
                .register_stage(
                    "extract_spectral_features",
                    extract_spectral_features,
                    reusable=True,
                    required_by_model=True,
                )
                .register_stage(
                    "random_noise_augment",
                    random_noise_augment,
                    reusable=False,
                    required_by_model=True,
                )
            )

            print("=" * 76)
            print("CUSTOM PIPELINE DEMO: Clinical Sensor Feature Extraction (5th Domain)")
            print(f"Dataset={dataset_size} samples | Batch={batch_size} | Epochs={total_epochs} ({total_steps} steps)")
            print("=" * 76)

            simulated_preemption_done = False
            global_step = 0
            while global_step < total_steps:
                epoch_idx = global_step // steps_per_epoch
                step_in_epoch = global_step % steps_per_epoch

                # Simulate epoch-start remote storage connection latency (isolated by Layer 1)
                connect_s = 0.25 if step_in_epoch == 0 else 0.0

                batch_ids = [
                    (step_in_epoch * batch_size + offset) % dataset_size
                    for offset in range(batch_size)
                ]
                batch_data = rt.prepare_batch(batch_ids, total_dataset_size=dataset_size)
                assert all("random_noise_augment" in item for item in batch_data)

                # Simulate a lightweight model forward/backward step (~12 ms)
                t_m0 = time.perf_counter()
                _ = sum(sum(item["random_noise_augment"]) for item in batch_data)
                time.sleep(0.012)
                model_s = time.perf_counter() - t_m0

                # Trigger one simulated spot preemption mid-Epoch 1 after a checkpoint exists
                if (not simulated_preemption_done) and global_step == steps_per_epoch + 4 and os.path.exists(ckpt_path):
                    simulated_preemption_done = True
                    resumed, state = rt.resume_if_exists(load_json_checkpoint)
                    assert resumed and state is not None
                    print(
                        f"  [Preemption Simulated] Crash at step {global_step} -> "
                        f"resumed cleanly from step {state['global_step']} (ckpt={os.path.basename(ckpt_path)})"
                    )
                    global_step = int(state["global_step"])
                    continue

                status = rt.after_step(
                    epoch_idx=epoch_idx,
                    step_in_epoch=step_in_epoch,
                    total_epochs=total_epochs,
                    steps_per_epoch=steps_per_epoch,
                    model_compute_s=model_s,
                    save_fn=save_json_checkpoint,
                    global_step=global_step,
                    connect_s=connect_s,
                )
                if status["checkpoint_written"]:
                    print(
                        f"  [Checkpoint] step={global_step + 1:>2d}/{total_steps} | "
                        f"interval={status['ckpt_interval_steps']} steps | "
                        f"cached={status['selected_stages']}"
                    )
                global_step += 1

            summary = rt.summary()
            print("-" * 76)
            print("FINAL RUNTIME SUMMARY:")
            print(f"  Layer 1 (Spike steps filtered) : {summary['spike_steps_filtered']}")
            print(f"  Layer 2+3A (Selected stages)   : {summary['selected_stages']} (DP={summary['dp_runtime_ms']} ms)")
            for d in summary["decisions"]:
                print(
                    f"    - {d['stage_name']:<26s}: accepted={str(d['accepted']):<5s} "
                    f"reason={d['reason']:<20s} mean_ms={d['profiled_mean_ms']:.2f}"
                )
            print(f"  Cache Stats                    : {summary['cache_stats']}")
            print(
                f"  Layer 3B (Checkpoints/Resumes) : {summary['num_checkpoints']} ckpts, "
                f"{summary['num_resumes']} resume, final interval={summary['ckpt_interval_steps']} steps"
            )
            print("=" * 76)

            assert summary["selected_stages"] == ["extract_spectral_features"]
            assert summary["cache_stats"]["hits"] > 0
            assert summary["cache_stats"]["evictions"] == 0
            assert summary["num_resumes"] == 1
            assert summary["spike_steps_filtered"] >= 3
            print("CUSTOM PIPELINE DEMO COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

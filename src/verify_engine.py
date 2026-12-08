"""Verification suite checking engine correctness, budget optimality, and time conservation."""

from __future__ import annotations

import csv
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.simulator import load_task_configs, TrainingSimulator


def main() -> None:
    with open(os.path.join(PROJECT_ROOT, "configs", "tasks.json"), "r", encoding="utf-8") as f:
        tasks = load_task_configs(json.load(f))
    with open(os.path.join(PROJECT_ROOT, "configs", "experiment_matrix.json"), "r", encoding="utf-8") as f:
        matrix = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "results", "summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "results", "stage_decisions.json"), "r", encoding="utf-8") as f:
        decisions = json.load(f)

    # 1. Verify exact time conservation across all raw runs
    for fname in ["raw_runs.csv", "ablation_results.csv", "budget_sensitivity.csv"]:
        fpath = os.path.join(PROJECT_ROOT, "results", fname)
        with open(fpath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            count = 0
            for row in reader:
                count += 1
                parts = (
                    float(row["connect_init_s"])
                    + float(row["steady_compute_s"])
                    + float(row["cache_io_s"])
                    + float(row["checkpoint_write_s"])
                    + float(row["recovery_replay_s"])
                )
                total = float(row["total_completion_s"])
                assert abs(parts - total) < 0.02, f"Accounting mismatch in {fname}: {parts} vs {total}"
                assert float(row["cache_used_mb"]) <= float(row["cache_budget_mb"]) + 1e-6
            assert count > 0, f"Empty {fname}"

    # 2. Verify short stages are strictly rejected across all 4 tasks
    expected_short = {
        "object_detection": {"annotation_parse", "lr_log_update"},
        "semantic_segmentation": {"class_id_remap", "batch_iou_log"},
        "audio_transcription": {"transcript_tokenize", "grad_norm_log"},
        "tabular_generalization": {"schema_cast_check", "metric_flush"},
    }
    for tid, short_set in expected_short.items():
        selected = set(decisions[tid]["selected_stages"])
        assert selected.isdisjoint(short_set), f"Short stage leaked into cache for {tid}: {selected & short_set}"
        assert len(selected) >= 1, f"Expected >=1 expensive stage cached for {tid}"

    # 3. Verify DP tight-budget optimality on Audio Transcription (240 MB budget)
    sim = TrainingSimulator(matrix["engine_hyperparameters"])
    asr_task = tasks["audio_transcription"]
    m_tight, plan_tight = sim.run(
        asr_task, "dynamic_stage_aware", "moderate", matrix["failure_regimes"]["moderate"], "tight", 11
    )
    assert plan_tight is not None
    assert plan_tight.selected_stages == ["mel_spectrogram_extract"], (
        f"Expected DP to choose mel_spectrogram_extract under tight 240MB budget, got {plan_tight.selected_stages}"
    )
    assert m_tight.cache_used_mb <= 240.0

    # 4. Verify dynamic_stage_aware outperforms baselines across all 4 tasks & both regimes
    for regime in ["moderate", "high_preemption"]:
        for tid in tasks:
            pmap = summary["primary"][regime][tid]
            dyn = pmap["dynamic_stage_aware"]["total_completion_s"]["mean"]
            for base in ["epoch_no_cache", "static_young_no_cache", "naive_cache_all"]:
                bval = pmap[base]["total_completion_s"]["mean"]
                assert dyn < bval, f"{regime}/{tid}: dynamic ({dyn}) >= {base} ({bval})"

    print("ALL VERIFICATION ASSERTIONS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

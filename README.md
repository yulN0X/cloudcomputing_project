# Dynamic Stage-Aware Caching and Checkpointing for Preemptible Cloud ML Training

**Course:** Technology Cloud Computing — Group Project (Topic 6: Fault Tolerance / Checkpointing)  
**Authors:** Fauzul Azim Gustiar, Rahardian Putra, Rafi Satrio Pratama, Arya Avani Az Azhar  
**Affiliation:** Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#3-public-wrapper-quickstart-framework-agnostic)
[![Zero Core Deps](https://img.shields.io/badge/core%20dependencies-zero%20(stdlib)-teal.svg)](#3-public-wrapper-quickstart-framework-agnostic)
[![Kaggle T4 Verified](https://img.shields.io/badge/Kaggle%20T4-72%20runs%20verified-orange.svg)](#2-empirical-benchmark-results)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 1. Overview & Three-Layer Architecture

Preemptible cloud GPU instances (Spot VMs, Kaggle/Colab GPUs) cut training bills sharply, yet naive checkpointing and indiscriminate data caching frequently degrade end-to-end throughput due to **epoch-start latency spikes**, **bounded-cache LRU thrashing**, and **static checkpoint intervals**.

This repository implements a **task- and framework-agnostic 3-layer runtime engine** (pure Python 3.10+ standard library, zero external core dependencies) wrapped in a plug-and-play public API (`AdaptiveTrainingRuntime`) and validated across **72 live NVIDIA Tesla T4 GPU runs**, **720 controlled discrete-event runs**, and a **5th non-PyTorch clinical sensor pipeline**:

1. **Layer 1 — Warm-Up & MAD Spike Isolator (`src/warmup_isolator.py`):** Quarantines opening-step connection jitter (`w_0 = 2`, post-restart) and Median Absolute Deviation spikes (`kappa = 3.5`) so profiler averages remain uncorrupted.
2. **Layer 2 — Deterministic `O(1)` Fast Stage Filter (`src/stage_filter.py`):** Rejects non-reusable stages (stochastic augmentations, model compute), short stages (`< 8 ms` or `< 6%` of step time), net-negative stages, and stages exceeding the cache budget `B`.
3. **Layer 3 — Joint Stage Caching & Dynamic Checkpointing (`src/dynamic_optimizer.py`, `src/real_stage_cache.py`):**
   - **Layer 3A (0-1 Knapsack DP Selector + Bounded LRU Cache):** Solves exact 0-1 knapsack DP (`0.003-0.034 ms`) strictly within storage budget `B` — achieving **zero bounded-cache LRU evictions (`0`)** across every workload, with automatic anti-thrashing abstention when raw artifacts exceed budget.
   - **Layer 3B (Online Bayesian Renewal-Reward Checkpointer):** Continuously updates checkpoint intervals from observed failures, measured write/reload overheads, and post-caching step speedups using atomic write-fsync-rename persistence.

<p align="center">
  <img src="results/figures/fig0_architecture.png" alt="Three-Layer Task-Agnostic Architecture and AdaptiveTrainingRuntime Wrapper" width="440">
</p>

---

## 2. Empirical Benchmark Results

### A. Real Kaggle NVIDIA Tesla T4 Benchmarks (72 Runs, 41,491 Logged Steps)

Evaluated on live **Kaggle NVIDIA Tesla T4 GPUs** across 4 heterogeneous domains (**3 paired seeds `[11, 22, 33]` x 6 policies = 72 full runs**, real pretrained backbones, real atomic `.pt` checkpoints, and real bounded disk caching, `0` NaN/Inf/errors):

| Task & Dataset | Pretrained Backbone | Budget (MB) | `epoch_no_cache` (s) | `static_young` (s) | `naive_cache_all` (s / Evict) | **`dynamic_stage_aware` (s / Cached / Evict)** | Speedup vs. Epoch / Naive |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Object Detection** (MS COCO 2017) | Faster R-CNN ResNet50-FPN v2 | 420 | 397.49 ± 115.73 | 315.26 ± 17.98 | 310.03 ± 19.46 (`0`) | **309.42 ± 21.92** (`image_decode_resize`, **`0`**) | **-22.2%** / **-0.2%** |
| **Semantic Segmentation** (Cityscapes) | DeepLabV3 ResNet50 | 280 | 1142.57 ± 383.28 | 781.86 ± 54.59 | 700.22 ± 10.42 (`4,289`) | **400.41 ± 27.89** (`mask_decode_quantize`, **`0`**) | **-65.0%** / **-42.8%** |
| **Audio ASR** (LibriSpeech) | Whisper-Tiny | 650 | 228.88 ± 71.21 | 194.30 ± 8.52 | 188.42 ± 10.22 (`9,069`) | **140.30 ± 14.19** (`mel_spectrogram_extract`, **`0`**) | **-38.7%** / **-25.5%** |
| **Video Action** (UCF101) | 3D ResNet-18 | 700 | 325.80 ± 21.41 | 321.21 ± 22.68 | 330.03 ± 24.25 (`5,384`) | **308.94 ± 13.83** (`none — anti-thrash`, **`0`**) | **-5.2%** / **-6.4%** |

> **Key Takeaway:** Across all 4 real benchmarks, `dynamic_stage_aware` finishes fastest on every task, cuts total completion time by **5.2%-65.0%** vs. epoch checkpointing and up to **42.8%** vs. naive cache-all, eliminates **18,742 combined mean LRU cache evictions down to 0**, solves 0-1 knapsack DP in **0.003-0.034 ms**, and preserves identical loss convergence under fault injection.

| Completion Time (4 Tasks) | Component Time Breakdown |
| :---: | :---: |
| ![Completion Time](results/figures/fig1_kaggle_completion_time.png) | ![Time Breakdown](results/figures/fig2_kaggle_time_breakdown.png) |

| Ablations & Bounded Cache Evictions | Fault-Recovery Loss Convergence |
| :---: | :---: |
| ![Ablation & Evictions](results/figures/fig3_kaggle_ablation_evictions.png) | ![Loss Convergence](results/figures/fig4_kaggle_loss_convergence.png) |

### B. Controlled Scalability Simulation (720 Runs) & 5th-Domain Demo

- **Controlled Discrete-Event Study (`results/summary.json`, 10 paired seeds, injected 1.52-2.05 s remote-storage connection spikes):**
  - **Moderate Failure (`MTBF = 45 s`):** Reduces completion time by **24.9%-38.8%** vs. Epoch and **10.8%-12.1%** vs. Naive across Detection, Segmentation, ASR, and Tabular workloads.
  - **High Preemption (`MTBF = 22 s`):** Reduces completion time by **45.6%-55.0%** vs. Epoch and **6.8%-10.1%** vs. Naive. Removing Layer 1 degrades completion time by **+14.9 s to +42.5 s** across every task.
- **5th-Domain Custom Pipeline Demo (`examples/custom_pipeline_demo.py`, pure stdlib):** Clinical Sensor Spectral Feature Extraction (`24` samples, `3` epochs, `36` steps) running directly through `AdaptiveTrainingRuntime` — filters `8` spike steps, selects only `extract_spectral_features` (`DP = 0.015 ms`), achieves `46` disk cache hits with `0` evictions, and executes `5` atomic checkpoints with `1` clean crash recovery at step `16`.

---

## 3. Public Wrapper Quickstart (Framework-Agnostic)

The core runtime has **zero external dependencies** and installs directly into any Python (`>= 3.10`) training loop (PyTorch, TensorFlow, JAX, scikit-learn, or custom ETL):

```bash
pip install git+https://github.com/yulN0X/cloudcomputing_project.git
```

Or run the standalone zero-dependency custom domain demo locally without installing anything:

```bash
python3 examples/custom_pipeline_demo.py
```

### Integrating `AdaptiveTrainingRuntime` Into Any Training Loop

```python
import time
from src import AdaptiveTrainingRuntime

with AdaptiveTrainingRuntime(
    cache_budget_mb=256.0,
    cache_tier="disk",
    ckpt_path="checkpoints/model_latest.pt",
    expected_mtbf_s=180.0,
) as rt:
    rt.register_stage("parse_meta", parse_meta_fn, reusable=True, required_by_model=False)
    rt.register_stage("heavy_decode", heavy_decode_fn, reusable=True, required_by_model=True)
    rt.register_stage("random_aug", random_aug_fn, reusable=False, required_by_model=True)

    resumed, state = rt.resume_if_exists(my_load_fn)
    for epoch in range(start_epoch, total_epochs):
        for step, batch_ids in enumerate(batches):
            batch = rt.prepare_batch(batch_ids, total_dataset_size=len(dataset))
            t0 = time.perf_counter()
            loss = train_step(batch)  # Your PyTorch / JAX / TF / custom step
            rt.after_step(
                epoch_idx=epoch,
                step_in_epoch=step,
                total_epochs=total_epochs,
                steps_per_epoch=len(batches),
                model_compute_s=time.perf_counter() - t0,
                save_fn=my_save_fn,
            )
    print(rt.summary())
```

---

## 4. Repository Structure

```text
.
├── CITATION.cff                             # Native GitHub academic citation metadata
├── LICENSE                                  # MIT License
├── pyproject.toml                           # PEP 621 package metadata (adaptive-ml-checkpoint v1.0.0)
├── requirements.txt                         # Optional GPU/PyTorch benchmark dependencies
├── README.md                                # Overview, benchmark results, & reproduction guide
├── configs/
│   ├── tasks.json                           # Task stage profiles for discrete-event simulation
│   └── experiment_matrix.json               # 10 paired seeds, failure regimes, policies, & ablations
├── examples/
│   └── custom_pipeline_demo.py              # Standalone 5th-domain custom pipeline demo (stdlib only)
├── notebooks/
│   ├── 01_kaggle_detection_coco.ipynb       # MS COCO 2017 + Faster R-CNN ResNet50-FPN v2
│   ├── 02_kaggle_segmentation_cityscapes.ipynb  # Cityscapes + DeepLabV3 ResNet50
│   ├── 03_kaggle_asr_librispeech.ipynb      # LibriSpeech + Whisper-Tiny
│   └── 04_kaggle_video_ucf101.ipynb         # UCF101 + 3D ResNet-18
├── src/
│   ├── __init__.py                          # Exports AdaptiveTrainingRuntime & StageSpec
│   ├── models.py                            # Core typed dataclasses (PipelineStage, CachePlan, metrics)
│   ├── warmup_isolator.py                   # Layer 1: Epoch-start connection & MAD spike isolator
│   ├── stage_filter.py                      # Layer 2: Deterministic O(1) short/non-reusable filter
│   ├── dynamic_optimizer.py                 # Layer 3: 0-1 Knapsack DP selector + online checkpointer
│   ├── real_stage_cache.py                  # Bounded LRU RAM/disk cache with serialization timing
│   ├── adaptive_runtime.py                  # Public framework-agnostic wrapper (AdaptiveTrainingRuntime)
│   ├── kaggle_datasets.py                   # Auto-discovering COCO, Cityscapes, LibriSpeech, UCF101 loaders
│   ├── kaggle_benchmark.py                  # Real pretrained-model training + atomic .pt checkpointing
│   ├── plot_kaggle_results.py               # Pure-stdlib pgfplots PDF & 300 DPI PNG figure generator
│   ├── simulator.py                         # Paired-seed discrete-event simulator
│   ├── baselines.py                         # Policy registry (4 policies + 3 ablations)
│   ├── run_experiments.py                   # Unified CLI (--mode simulate | kaggle | demo)
│   ├── verify_engine.py                     # Core engine & simulation invariant verification suite
│   └── verify_kaggle_components.py          # Cache, dataset, notebook, & public wrapper test suite
└── results/
    ├── kaggle_real/                         # 16 audited raw Kaggle T4 CSV/JSON logs (72 runs)
    ├── figures/                             # Vector PDFs, 300 DPI PNGs, & aggregated JSON/MD summaries
    ├── raw_runs.csv                         # 720-run controlled simulation raw logs
    ├── ablation_results.csv                 # Controlled simulation ablation breakdown
    ├── budget_sensitivity.csv               # Tight / medium / generous cache budget sweep
    ├── stage_decisions.json                 # Controlled simulation Layer 2/3A decisions
    ├── summary.json                         # Aggregated controlled simulation statistics
    └── latex_tables.tex                     # Auto-generated LaTeX summary tables
```

---

## 5. Reproduction Instructions

### A. Run Automated Verification Suites (Zero External Packages)
```bash
python3 src/verify_kaggle_components.py
python3 src/verify_engine.py
python3 examples/custom_pipeline_demo.py
```

### B. Regenerate Publication Figures & Summary Tables from Raw Kaggle Data
Requires `pdflatex` (with `pgfplots`) and Ghostscript (`gs`), with zero Python third-party packages:
```bash
python3 -m src.plot_kaggle_results
```
Generates `results/figures/kaggle_summary.json`, `results/figures/kaggle_summary_table.md`, and `results/figures/fig1..fig4.{pdf,png}`.

### C. Run Discrete-Event Controlled Simulation (720 Runs, ~40s on CPU)
```bash
python3 -m src.run_experiments --mode simulate
```

### D. Reproduce Real GPU Benchmarks on Kaggle (Tesla T4)
Import any notebook in `notebooks/` into Kaggle with **Accelerator: GPU T4** and attach its verified public dataset:
1. `notebooks/01_kaggle_detection_coco.ipynb` → [awsaf49/coco-2017-dataset](https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset)
2. `notebooks/02_kaggle_segmentation_cityscapes.ipynb` → [dansbecker/cityscapes-image-pairs](https://www.kaggle.com/datasets/dansbecker/cityscapes-image-pairs)
3. `notebooks/03_kaggle_asr_librispeech.ipynb` → [pypiahmad/librispeech-asr-corpus](https://www.kaggle.com/datasets/pypiahmad/librispeech-asr-corpus)
4. `notebooks/04_kaggle_video_ucf101.ipynb` → [matthewjansen/ucf101-action-recognition](https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition)

---

## 6. Citation

If you use this codebase or benchmark dataset in your work, please cite it via GitHub's **"Cite this repository"** button (`CITATION.cff`) or the BibTeX entry below:

```bibtex
@software{gustiar2026adaptive,
  author  = {Gustiar, Fauzul Azim and Putra, Rahardian and Pratama, Rafi Satrio and Azhar, Arya Avani Az},
  title   = {Dynamic Stage-Aware Caching and Checkpointing for Preemptible Cloud Machine Learning Training},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/yulN0X/cloudcomputing_project}
}
```

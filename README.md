# Dynamic Stage-Aware Caching and Checkpointing for Preemptible Cloud ML Training

**Course:** Technology Cloud Computing — Group Project (Topic 6: Fault Tolerance / Checkpointing)  
**Authors:** Fauzul Azim Gustiar, Rahardian Putra, Rafi Satrio Pratama, Arya Avani Az Azhar (`aryavnzh10@gmail.com`)  
**Affiliation:** Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#3-public-wrapper-quickstart-framework-agnostic)
[![Zero Core Deps](https://img.shields.io/badge/core%20dependencies-zero%20(stdlib)-teal.svg)](#3-public-wrapper-quickstart-framework-agnostic)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## 1. Overview & Three-Layer Architecture

Preemptible cloud GPU instances (Spot VMs, Kaggle/Colab GPUs) drastically reduce training cost, yet naive checkpointing and indiscriminate data caching frequently degrade end-to-end throughput due to **epoch-start latency spikes**, **cache thrashing under bounded local storage**, and **static checkpoint intervals**.

This repository implements a **task- and framework-agnostic 3-layer runtime engine** (pure Python standard library, zero external core dependencies) plus a plug-and-play public wrapper (`AdaptiveTrainingRuntime`) validated across **4 real-world pretrained deep learning benchmarks on Kaggle NVIDIA Tesla T4 GPUs (72 runs, 41,491 logged steps)**:

1. **Layer 1 — Warmup & Spike Isolator (`src/warmup_isolator.py`):** Filters epoch-start connection jitter and Median Absolute Deviation (MAD) transient spikes so profiler statistics remain uncorrupted.
2. **Layer 2 — Fast Stage Filter (`src/stage_filter.py`):** Deterministic $O(1)$ rule-based filter rejecting non-reusable stages (e.g., stochastic augmentation, model forward/backward), ultra-short stages (`< 8 ms` or `< 6%` of step time), and stages exceeding the storage budget before optimization.
3. **Layer 3 — Joint Stage Caching & Dynamic Checkpointing (`src/dynamic_optimizer.py`, `src/real_stage_cache.py`):**
   - **Layer 3A (0-1 Knapsack DP Selector):** Selects the exact budget-feasible subset of preprocessing stages maximizing amortized net savings inside a bounded LRU RAM/disk cache — achieving **zero cache thrashing (`0` LRU evictions)** across every workload.
   - **Layer 3B (Online Renewal-Reward Checkpointer):** Continuously updates checkpoint intervals using Bayesian failure-rate tracking and measured write/reload overheads, adapting cleanly as cached stages accelerate post-warmup epochs.

---

## 2. Real Kaggle Tesla T4 Benchmark Results

Evaluated on live **NVIDIA Tesla T4 GPUs** across 4 heterogeneous domains (**3 paired seeds `[11, 22, 33]` × 6 policies = 72 full runs**, real pretrained backbones, real atomic `.pt` checkpoints, and real bounded disk caching):

| Task & Dataset | Pretrained Backbone | Budget (MB) | `epoch_no_cache` (s) | `static_young` (s) | `naive_cache_all` (s / Evict) | **`dynamic_stage_aware` (s / Cached / Evict)** | Speedup vs. Epoch / Naive |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Object Detection** (MS COCO 2017) | Faster R-CNN ResNet50-FPN v2 | 420 | 397.49 ± 115.73 | 315.26 ± 17.98 | 310.03 ± 19.46 (`0`) | **309.42 ± 21.92** (`image_decode_resize`, **`0`**) | **-22.2%** / **-0.2%** |
| **Semantic Segmentation** (Cityscapes) | DeepLabV3 ResNet50 | 280 | 1142.57 ± 383.28 | 781.86 ± 54.59 | 700.22 ± 10.42 (`4,289`) | **400.41 ± 27.89** (`mask_decode_quantize`, **`0`**) | **-65.0%** / **-42.8%** |
| **Audio ASR** (LibriSpeech) | Whisper-Tiny | 650 | 228.88 ± 71.21 | 194.30 ± 8.52 | 188.42 ± 10.22 (`9,069`) | **140.30 ± 14.19** (`mel_spectrogram_extract`, **`0`**) | **-38.7%** / **-25.5%** |
| **Video Action** (UCF101) | 3D ResNet-18 | 700 | 325.80 ± 21.41 | 321.21 ± 22.68 | 330.03 ± 24.25 (`5,384`) | **308.94 ± 13.83** (`none — anti-thrash`, **`0`**) | **-5.2%** / **-6.4%** |

> **Key Takeaway:** Across all 4 real benchmarks, `dynamic_stage_aware` finishes fastest on every task, cuts total completion time by **5.2%–65.0%** vs. epoch checkpointing and up to **42.8%** vs. naive cache-all, eliminates **18,742 combined mean LRU cache evictions down to 0**, solves the 0-1 Knapsack DP in **0.003–0.034 ms**, and preserves identical training loss convergence under fault injection.

### Publication Figures (Generated from `results/kaggle_real/`)

| Completion Time (4 Tasks) | Component Time Breakdown |
| :---: | :---: |
| ![Completion Time](results/figures/fig1_kaggle_completion_time.png) | ![Time Breakdown](results/figures/fig2_kaggle_time_breakdown.png) |

| Ablations & Bounded Cache Evictions | Fault-Recovery Loss Convergence |
| :---: | :---: |
| ![Ablation & Evictions](results/figures/fig3_kaggle_ablation_evictions.png) | ![Loss Convergence](results/figures/fig4_kaggle_loss_convergence.png) |

---

## 3. Public Wrapper Quickstart (Framework-Agnostic)

The core engine has **zero external dependencies** and can be installed directly into any Python (`>= 3.10`) training pipeline (PyTorch, TensorFlow, JAX, scikit-learn, or custom ETL):

```bash
pip install git+https://github.com/yulN0X/cloudcomputing_project.git
```

Or run the standalone zero-dependency custom domain demo (Clinical Sensor Spectral Pipeline) locally without installing anything:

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
├── LICENSE                              # MIT License
├── pyproject.toml                       # PEP 621 package metadata (adaptive-ml-checkpoint)
├── requirements.txt                     # Optional GPU/PyTorch benchmark dependencies
├── README.md                            # Project overview, benchmark results, & quickstart
├── configs/
│   ├── tasks.json                       # Task stage profiles for discrete-event simulation
│   └── experiment_matrix.json           # 10 paired seeds, failure regimes, policies, & ablations
├── examples/
│   └── custom_pipeline_demo.py          # Standalone 5th-domain custom pipeline demo (stdlib only)
├── notebooks/
│   ├── 01_kaggle_detection_coco.ipynb       # MS COCO 2017 + Faster R-CNN ResNet50-FPN v2
│   ├── 02_kaggle_segmentation_cityscapes.ipynb  # Cityscapes + DeepLabV3 ResNet50
│   ├── 03_kaggle_asr_librispeech.ipynb      # LibriSpeech + Whisper-Tiny
│   └── 04_kaggle_video_ucf101.ipynb         # UCF101 + 3D ResNet-18
├── src/
│   ├── __init__.py                      # Exports AdaptiveTrainingRuntime & StageSpec
│   ├── models.py                        # Core typed dataclasses (PipelineStage, CachePlan, metrics)
│   ├── warmup_isolator.py               # Layer 1: Epoch-start connection & MAD spike isolator
│   ├── stage_filter.py                  # Layer 2: Deterministic O(1) short/non-reusable filter
│   ├── dynamic_optimizer.py             # Layer 3: 0-1 Knapsack DP selector + online checkpointer
│   ├── real_stage_cache.py              # Bounded LRU RAM/disk cache with serialization timing
│   ├── adaptive_runtime.py              # Public framework-agnostic wrapper (AdaptiveTrainingRuntime)
│   ├── kaggle_datasets.py               # Auto-discovering COCO, Cityscapes, LibriSpeech, UCF101 loaders
│   ├── kaggle_benchmark.py              # Real pretrained-model training + atomic .pt checkpointing
│   ├── plot_kaggle_results.py           # Pure-stdlib pgfplots PDF & 300 DPI PNG figure generator
│   ├── simulator.py                     # Paired-seed discrete-event simulator
│   ├── baselines.py                     # Policy registry (4 policies + 3 ablations)
│   ├── run_experiments.py               # Unified CLI (--mode simulate | kaggle | demo)
│   ├── verify_engine.py                 # Core engine & simulation invariant verification suite
│   └── verify_kaggle_components.py      # Cache, dataset, notebook, & public wrapper test suite
├── results/
│   ├── kaggle_real/                     # 16 audited raw Kaggle T4 CSV/JSON benchmark logs (72 runs)
│   └── figures/                         # Vector PDFs, 300 DPI PNGs, & aggregated JSON/MD summaries
└── paper/
    ├── main.tex                         # IEEEtran 2-column conference manuscript
    ├── references.bib                   # Verified BibTeX bibliography
    └── main.pdf                         # Compiled IEEE PDF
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

### E. Compile the IEEE Paper PDF (`paper/main.pdf`)
```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

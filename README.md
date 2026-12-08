# Dynamic Stage-Aware Caching and Checkpointing for Cloud Machine Learning Training

**Course:** Cloud Computing (`Technology Cloud Computing`) — Group Paper Project (Topic 6: Fault Tolerance / Checkpointing)  
**Team:** Fauzul Azim Gustiar, Rahardian Putra, Rafi Satrio Pratama, Arya Avani Az Azhar (`aryavnzh10@gmail.com`) — Department of Statistics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia.

---

## 1. Repository Structure

```text
project_revisi/
├── LICENSE                      # MIT License
├── README.md                    # Setup and full reproduction instructions
├── KAGGLE_GUIDE.md              # Step-by-step GitHub + Kaggle GPU real-data execution guide
├── PENJELASAN_TAHAPAN.md        # Step-by-step Bahasa Indonesia explanation (Stages 1–5)
├── requirements.txt             # Optional dependencies for --mode torch and Kaggle GPU
├── configs/
│   ├── tasks.json               # Stage profiles for 3 core tasks + 1 generalization probe
│   └── experiment_matrix.json   # 10 paired seeds, failure regimes, policies, and ablations
├── notebooks/                   # Ready-to-import Kaggle GPU notebooks (COCO, Cityscapes, LibriSpeech, UCF101)
├── src/
│   ├── __init__.py
│   ├── models.py                # Typed stage, decision, and metrics dataclasses
│   ├── warmup_isolator.py       # Layer 1: Epoch-start connection & MAD spike isolator
│   ├── stage_filter.py          # Layer 2: Rule-based (if-else) short-stage fast rejector
│   ├── dynamic_optimizer.py     # Layer 3: 0-1 Knapsack DP cache selector + online renewal checkpointer
│   ├── real_stage_cache.py      # Bounded LRU RAM/disk stage cache for real PyTorch runs
│   ├── kaggle_datasets.py       # Auto-discovering COCO 2017, Cityscapes, LibriSpeech, UCF101 loaders
│   ├── kaggle_benchmark.py      # Real pretrained-model training + .pt checkpointing + fault injection
│   ├── simulator.py             # Paired-seed discrete-event simulator with exact time conservation
│   ├── baselines.py             # Policy registry (4 policies + 3 ablations)
│   ├── real_torch_adapter.py    # Executable PyTorch adapter (VOC Detection, VOC Seg, LibriSpeech, Tabular)
│   ├── run_experiments.py       # CLI runner (--mode simulate | --mode torch)
│   └── verify_engine.py         # Automated verification suite
├── results/                     # Generated CSV, JSON, and LaTeX summary outputs
└── paper/
    ├── main.tex                 # IEEEtran 2-column conference manuscript (6 pages)
    ├── references.bib           # 26 verified references (22/26 = 84.6% 2023–2026 journals)
    └── main.pdf                 # Compiled IEEE PDF
```

---

## 2. Workloads, Benchmark Sources, Seeds, and Hardware

- **Workloads (`configs/tasks.json`):**
  1. `object_detection`: SSDLite320-MobileNetV3 / Faster R-CNN on **Pascal VOC 2012** (Everingham et al., IJCV 2015).
  2. `semantic_segmentation`: DeepLabV3-MobileNetV3 on **Pascal VOC 2012** (Everingham et al., IJCV 2015).
  3. `audio_transcription`: Conformer-CTC on **LibriSpeech** (Panayotov et al., ICASSP 2015).
  4. `tabular_generalization`: Temporal-MLP inspired by **MIMIC-IV** tabular preprocessing (Suleimenova et al., IEEE Access 2026) — evaluated with the unmodified engine to test cross-task robustness.
- **Paired Random Seeds (`configs/experiment_matrix.json`):** `[11, 22, 33, 44, 55, 66, 77, 88, 99, 110]` (10 paired seeds using SHA-256 keyed Poisson failure streams).
- **Hardware / Execution Environment:**
  - `--mode simulate`: Pure Python 3 standard library (`Python >= 3.10`, tested on macOS with Python 3.14.8; requires zero external packages).
  - `--mode torch`: Tested interface for PyTorch `2.6.0` + TorchVision `0.21.0` + TorchAudio `2.6.0` on CPU/CUDA (e.g., Google Colab or cloud GPU VM).

---

## 3. Exact Commands to Reproduce All Tables, Figures, and Paper

### A. Run All Experiments and Generate Results (Zero External Packages)
```bash
cd project_revisi
python3 -m src.run_experiments --mode simulate
python3 src/verify_engine.py
```
By default, `--mode simulate` prints live stage-by-stage progress in the terminal (`TAHAP 0` single-run Layer 1–3 walkthrough, `TAHAP 1 & 2` per-task stage filtering & policy comparisons, `TAHAP 3` ablation table, and `TAHAP 4` budget sensitivity). Pass `--no-walkthrough` to skip the step-by-step walkthrough or `--quiet` to print only the final two-line summary.
This executes 320 primary runs + 160 ablation runs + 240 budget-sensitivity runs (`720` runs total, ~40s on CPU) and populates:
- `results/raw_runs.csv` (source for **Table II** and **Fig. 2**)
- `results/stage_decisions.json` (source for **Table I**)
- `results/ablation_results.csv` (source for **Table III**)
- `results/budget_sensitivity.csv` (source for **Fig. 3**)
- `results/summary.json` & `results/latex_tables.tex`

### B. Compile the IEEE Paper PDF (`paper/main.pdf`)
```bash
cd project_revisi/paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

### C. Run Live PyTorch Adapter on GPU / Colab (Optional)
```bash
pip install -r requirements.txt
python3 -m src.run_experiments --mode torch --task all
```

### D. Import References into Mendeley / Zotero
1. Open **Mendeley Reference Manager** (or **Zotero**).
2. Click **Add New -> Import Library -> BibTeX (`.bib`)** and select `paper/references.bib`.
3. Set citation style to **IEEE** (`26` references total; `22/26 = 84.6%` peer-reviewed journals from `2023–2026`, all with verified DOIs).

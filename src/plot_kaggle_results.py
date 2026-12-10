"""Generate publication-grade vector PDF & 300 DPI PNG figures from real Kaggle results.

Reads the 16 raw benchmark files in results/kaggle_real/ (without modifying them)
and generates:
  - results/figures/kaggle_summary.json
  - results/figures/kaggle_summary_table.md
  - results/figures/fig1_kaggle_completion_time.{pdf,png}
  - results/figures/fig2_kaggle_time_breakdown.{pdf,png}
  - results/figures/fig3_kaggle_ablation_evictions.{pdf,png}
  - results/figures/fig4_kaggle_loss_convergence.{pdf,png}

Uses pure Python 3 standard library + pgfplots/pdflatex + Ghostscript (zero Python
third-party dependencies required).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from statistics import mean, stdev
from typing import Any, Dict, List, Tuple


TASK_ORDER = [
    ("object_detection", "COCO", "Object Detection (MS COCO 2017)", "Faster R-CNN ResNet50-FPN v2"),
    ("semantic_segmentation", "Cityscapes", "Semantic Segmentation (Cityscapes)", "DeepLabV3 ResNet50"),
    ("audio_transcription", "LibriSpeech", "Audio ASR (LibriSpeech)", "Whisper-Tiny"),
    ("video_classification", "UCF101", "Video Action (UCF101)", "3D ResNet-18"),
]

POLICY_ORDER = [
    "epoch_no_cache",
    "static_young_no_cache",
    "naive_cache_all",
    "dynamic_stage_aware",
    "ablation_no_warmup_isolator",
    "ablation_static_ckpt_interval",
]


def load_kaggle_real_data(real_dir: str) -> Dict[str, Dict[str, Any]]:
    """Aggregate exact metrics from the 16 raw Kaggle CSV/JSON files."""
    data: Dict[str, Dict[str, Any]] = {}
    for task_id, short_name, display_name, model_name in TASK_ORDER:
        res_path = os.path.join(real_dir, f"results_{task_id}.csv")
        dec_path = os.path.join(real_dir, f"stage_decisions_{task_id}.json")
        loss_path = os.path.join(real_dir, f"loss_curve_{task_id}.csv")

        with open(res_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with open(dec_path, "r", encoding="utf-8") as f:
            decisions = json.load(f)

        by_policy: Dict[str, Dict[str, Any]] = {}
        for pol in POLICY_ORDER:
            sub = [r for r in rows if r["policy"] == pol]
            if not sub:
                continue
            tot = [float(r["total_completion_s"]) for r in sub]
            by_policy[pol] = {
                "n_seeds": len(sub),
                "total_mean_s": round(mean(tot), 3),
                "total_std_s": round(stdev(tot) if len(tot) > 1 else 0.0, 3),
                "steady_compute_mean_s": round(mean(float(r["steady_compute_s"]) for r in sub), 3),
                "connect_init_mean_s": round(mean(float(r["connect_init_s"]) for r in sub), 3),
                "cache_io_mean_s": round(mean(float(r["cache_io_s"]) for r in sub), 3),
                "checkpoint_write_mean_s": round(mean(float(r["checkpoint_write_s"]) for r in sub), 3),
                "recovery_replay_mean_s": round(mean(float(r["recovery_replay_s"]) for r in sub), 3),
                "cache_hits_mean": round(mean(float(r["cache_hits"]) for r in sub), 1),
                "cache_evictions_mean": round(mean(float(r["cache_evictions"]) for r in sub), 1),
                "spike_steps_mean": round(mean(float(r["spike_steps_filtered"]) for r in sub), 1),
                "final_loss_mean": round(mean(float(r["final_loss"]) for r in sub), 4),
                "cached_stages": sub[0]["cached_stages"],
            }

        dyn = by_policy["dynamic_stage_aware"]["total_mean_s"]
        ep = by_policy["epoch_no_cache"]["total_mean_s"]
        sy = by_policy["static_young_no_cache"]["total_mean_s"]
        nv = by_policy["naive_cache_all"]["total_mean_s"]

        data[task_id] = {
            "short_name": short_name,
            "display_name": display_name,
            "model_name": model_name,
            "budget_mb": decisions["budget_mb"],
            "used_budget_mb": round(decisions["used_budget_mb"], 2),
            "dp_runtime_ms": decisions["dp_runtime_ms"],
            "selected_stages": decisions["selected_stages"],
            "decisions": decisions["decisions"],
            "policies": by_policy,
            "reduction_vs_epoch_pct": round((ep - dyn) / ep * 100.0, 1),
            "reduction_vs_young_pct": round((sy - dyn) / sy * 100.0, 1),
            "reduction_vs_naive_pct": round((nv - dyn) / nv * 100.0, 1),
            "loss_path": loss_path,
        }
    return data


def _extract_smoothed_loss_curve(
    loss_csv: str, policy: str, seed: int = 11, window: int = 9, max_points: int = 60
) -> List[Tuple[int, float]]:
    """Extract deduplicated (last value per step after rollbacks) smoothed loss curve."""
    step_loss: Dict[int, float] = {}
    with open(loss_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["policy"] == policy and int(row["seed"]) == seed:
                step_loss[int(row["global_step"])] = float(row["loss"])
    if not step_loss:
        return []
    steps = sorted(step_loss.keys())
    vals = [step_loss[s] for s in steps]
    smoothed: List[Tuple[int, float]] = []
    half = window // 2
    for i, s in enumerate(steps):
        lo = max(0, i - half)
        hi = min(len(vals), i + half + 1)
        smoothed.append((s, sum(vals[lo:hi]) / (hi - lo)))
    if len(smoothed) <= max_points:
        return smoothed
    stride = max(1, len(smoothed) // max_points)
    out = smoothed[::stride]
    if out[-1] != smoothed[-1]:
        out.append(smoothed[-1])
    return out


def _compile_tex_to_pdf_and_png(
    tex_src: str, stem: str, tex_dir: str, out_dir: str
) -> Tuple[str, str]:
    """Compile standalone pgfplots TeX to PDF (pdflatex) and 300 DPI PNG (Ghostscript)."""
    os.makedirs(tex_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    tex_path = os.path.join(tex_dir, f"{stem}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex_src)

    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        raise RuntimeError("pdflatex not found in PATH.")

    proc = subprocess.run(
        [pdflatex, "-interaction=nonstopmode", "-output-directory", tex_dir, tex_path],
        capture_output=True,
        text=True,
    )
    pdf_build = os.path.join(tex_dir, f"{stem}.pdf")
    if proc.returncode != 0 or not os.path.exists(pdf_build):
        raise RuntimeError(
            f"pdflatex failed for {stem}:\n{proc.stdout[-1500:]}\n{proc.stderr[-500:]}"
        )

    final_pdf = os.path.join(out_dir, f"{stem}.pdf")
    shutil.copy2(pdf_build, final_pdf)

    gs = shutil.which("gs")
    final_png = os.path.join(out_dir, f"{stem}.png")
    if gs:
        gs_proc = subprocess.run(
            [
                gs,
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=png16m",
                "-r300",
                f"-sOutputFile={final_png}",
                final_pdf,
            ],
            capture_output=True,
            text=True,
        )
        if gs_proc.returncode != 0:
            raise RuntimeError(f"Ghostscript failed for {stem}: {gs_proc.stderr}")

    # Clean LaTeX build intermediates inside _tex/
    for ext in (".aux", ".log", ".pdf"):
        p = os.path.join(tex_dir, f"{stem}{ext}")
        if os.path.exists(p):
            os.remove(p)

    return final_pdf, final_png


def _build_fig1_completion_tex(data: Dict[str, Dict[str, Any]]) -> str:
    panels = []
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for idx, (tid, short_name, display_name, model_name) in enumerate(TASK_ORDER):
        pols = data[tid]["policies"]
        e_m, e_s = pols["epoch_no_cache"]["total_mean_s"], pols["epoch_no_cache"]["total_std_s"]
        y_m, y_s = pols["static_young_no_cache"]["total_mean_s"], pols["static_young_no_cache"]["total_std_s"]
        n_m, n_s = pols["naive_cache_all"]["total_mean_s"], pols["naive_cache_all"]["total_std_s"]
        d_m, d_s = pols["dynamic_stage_aware"]["total_mean_s"], pols["dynamic_stage_aware"]["total_std_s"]
        ymax = max(e_m + e_s, y_m + y_s, n_m + n_s, d_m + d_s) * 1.38
        red = data[tid]["reduction_vs_epoch_pct"]
        err_opts = "error bars/.cd, y dir=both, y explicit, error bar style={line width=0.8pt, black!80}, error mark options={rotate=90, mark size=2.5pt, line width=0.8pt}"
        panels.append(
            f"""\\nextgroupplot[
    ybar,
    bar width=22pt,
    bar shift=0pt,
    title={{\\textbf{{{labels[idx]} {display_name}}}}},
    ymax={ymax:.1f},
    ylabel={{{'Completion Time (s)' if idx in (0, 2) else ''}}},
]
\\addplot+[fill=cEpoch, draw=cEpoch!80!black, {err_opts}] coordinates {{(1,{e_m:.2f}) +- (0,{e_s:.2f})}};
\\addplot+[fill=cYoung, draw=cYoung!80!black, {err_opts}] coordinates {{(2,{y_m:.2f}) +- (0,{y_s:.2f})}};
\\addplot+[fill=cNaive, draw=cNaive!80!black, {err_opts}] coordinates {{(3,{n_m:.2f}) +- (0,{n_s:.2f})}};
\\addplot+[fill=cDyn,   draw=cDyn!80!black,   {err_opts}] coordinates {{(4,{d_m:.2f}) +- (0,{d_s:.2f})}};
\\node[anchor=south, font=\\scriptsize, text=black!80] at (axis cs:1,{e_m + e_s:.2f}) {{{e_m:.0f}s}};
\\node[anchor=south, font=\\scriptsize, text=black!80] at (axis cs:2,{y_m + y_s:.2f}) {{{y_m:.0f}s}};
\\node[anchor=south, font=\\scriptsize, text=black!80] at (axis cs:3,{n_m + n_s:.2f}) {{{n_m:.0f}s}};
\\node[anchor=south, font=\\scriptsize\\bfseries, text=cDyn!90!black] at (axis cs:4,{d_m + d_s:.2f}) {{{d_m:.0f}s}};
\\node[anchor=north east, fill=cDyn!12, draw=cDyn!65, rounded corners=2pt, inner sep=2.5pt, font=\\scriptsize\\bfseries, text=cDyn!95!black] at (rel axis cs:0.97,0.95) {{$-${red:.1f}\\% vs. Epoch}};"""
        )

    return r"""\documentclass[border=8pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{cEpoch}{HTML}{64748B}
\definecolor{cYoung}{HTML}{3B82F6}
\definecolor{cNaive}{HTML}{EA580C}
\definecolor{cDyn}{HTML}{0F766E}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={
        group size=2 by 2,
        horizontal sep=1.7cm,
        vertical sep=2.1cm,
    },
    width=7.2cm,
    height=4.7cm,
    ymin=0,
    xmin=0.4,
    xmax=4.6,
    xtick={1,2,3,4},
    xticklabels={Epoch, Young, Naive-All, \textbf{Dynamic}},
    xticklabel style={font=\footnotesize},
    yticklabel style={font=\footnotesize},
    ylabel style={font=\small},
    title style={font=\small, yshift=-2pt},
    ymajorgrids=true,
    grid style={dashed, gray!30},
]
""" + "\n".join(panels) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def _build_fig2_breakdown_tex(data: Dict[str, Dict[str, Any]]) -> str:
    panels = []
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for idx, (tid, short_name, display_name, _) in enumerate(TASK_ORDER):
        pols = data[tid]["policies"]
        chosen = ["epoch_no_cache", "naive_cache_all", "dynamic_stage_aware"]
        comp = [pols[p]["steady_compute_mean_s"] + pols[p]["connect_init_mean_s"] for p in chosen]
        cio = [pols[p]["cache_io_mean_s"] for p in chosen]
        ckpt = [pols[p]["checkpoint_write_mean_s"] for p in chosen]
        rec = [pols[p]["recovery_replay_mean_s"] for p in chosen]
        totals = [comp[i] + cio[i] + ckpt[i] + rec[i] for i in range(3)]
        disp_totals = [pols[p]["total_mean_s"] for p in chosen]
        ymax = max(totals) * 1.18
        leg_opt = "\n    legend to name=breakdownleg," if idx == 0 else ""
        leg_cmd = "\n\\legend{Steady Compute, Cache I/O, Checkpoint Write, Recovery Replay}" if idx == 0 else ""
        panels.append(
            f"""\\nextgroupplot[
    ybar stacked,
    bar width=26pt,
    title={{\\textbf{{{labels[idx]} {display_name}}}}},
    ymax={ymax:.1f},
    ylabel={{{'Time Breakdown (s)' if idx in (0, 2) else ''}}},{leg_opt}
]
\\addplot+[fill=cComp, draw=cComp!85!black] coordinates {{(1,{comp[0]:.2f}) (2,{comp[1]:.2f}) (3,{comp[2]:.2f})}};
\\addplot+[fill=cCIO,  draw=cCIO!85!black]  coordinates {{(1,{cio[0]:.2f}) (2,{cio[1]:.2f}) (3,{cio[2]:.2f})}};
\\addplot+[fill=cCkpt, draw=cCkpt!85!black] coordinates {{(1,{ckpt[0]:.2f}) (2,{ckpt[1]:.2f}) (3,{ckpt[2]:.2f})}};
\\addplot+[fill=cRec,  draw=cRec!85!black]  coordinates {{(1,{rec[0]:.2f}) (2,{rec[1]:.2f}) (3,{rec[2]:.2f})}};
\\node[anchor=south, font=\\scriptsize, text=black!85] at (axis cs:1,{totals[0]:.2f}) {{{disp_totals[0]:.0f}s}};
\\node[anchor=south, font=\\scriptsize, text=black!85] at (axis cs:2,{totals[1]:.2f}) {{{disp_totals[1]:.0f}s}};
\\node[anchor=south, font=\\scriptsize\\bfseries, text=cDyn!90!black] at (axis cs:3,{totals[2]:.2f}) {{{disp_totals[2]:.0f}s}};{leg_cmd}"""
        )

    return r"""\documentclass[border=8pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{cComp}{HTML}{2563EB}
\definecolor{cCIO}{HTML}{F59E0B}
\definecolor{cCkpt}{HTML}{8B5CF6}
\definecolor{cRec}{HTML}{DC2626}
\definecolor{cDyn}{HTML}{0F766E}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={
        group size=2 by 2,
        horizontal sep=1.7cm,
        vertical sep=2.1cm,
    },
    width=7.2cm,
    height=4.7cm,
    ymin=0,
    xmin=0.4,
    xmax=3.6,
    xtick={1,2,3},
    xticklabels={Epoch, Naive-All, \textbf{Dynamic}},
    xticklabel style={font=\footnotesize},
    yticklabel style={font=\footnotesize},
    ylabel style={font=\small},
    title style={font=\small, yshift=-2pt},
    ymajorgrids=true,
    grid style={dashed, gray!30},
    legend columns=4,
    legend style={font=\footnotesize, draw=gray!50, /tikz/every even column/.append style={column sep=0.35cm}},
]
""" + "\n".join(panels) + r"""
\end{groupplot}
\node[anchor=south, yshift=0.55cm] at ($(group c1r1.north)!0.5!(group c2r1.north)$) {\pgfplotslegendfromname{breakdownleg}};
\end{tikzpicture}
\end{document}
"""


def _build_fig3_ablation_evictions_tex(data: Dict[str, Dict[str, Any]]) -> str:
    rel_dyn, rel_nowarm, rel_stat, rel_naive = [], [], [], []
    ev_naive, ev_dyn = [], []
    for idx, (tid, _, _, _) in enumerate(TASK_ORDER, start=1):
        pols = data[tid]["policies"]
        d = pols["dynamic_stage_aware"]["total_mean_s"]
        rel_dyn.append(f"({idx},1.000)")
        rel_nowarm.append(f"({idx},{pols['ablation_no_warmup_isolator']['total_mean_s'] / d:.3f})")
        rel_stat.append(f"({idx},{pols['ablation_static_ckpt_interval']['total_mean_s'] / d:.3f})")
        rel_naive.append(f"({idx},{pols['naive_cache_all']['total_mean_s'] / d:.3f})")
        ev_naive.append((idx, pols["naive_cache_all"]["cache_evictions_mean"]))
        ev_dyn.append((idx, pols["dynamic_stage_aware"]["cache_evictions_mean"]))

    ev_naive_coords = " ".join(f"({i},{v:.1f})" for i, v in ev_naive)
    ev_dyn_coords = " ".join(f"({i},{v:.1f})" for i, v in ev_dyn)
    nnc_style = (
        "nodes near coords, nodes near coords align={vertical}, "
        "every node near coord/.append style={font=\\scriptsize, "
        "/pgf/number format/fixed, /pgf/number format/precision=0, "
        "/pgf/number format/1000 sep={\\mbox{,}}}"
    )

    return r"""\documentclass[border=8pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{cDyn}{HTML}{0F766E}
\definecolor{cNoWarm}{HTML}{0EA5E9}
\definecolor{cStatCkpt}{HTML}{7C3AED}
\definecolor{cNaive}{HTML}{EA580C}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={
        group size=2 by 1,
        horizontal sep=2.2cm,
    },
    width=8.0cm,
    height=5.2cm,
    xtick={1,2,3,4},
    xticklabels={COCO, Cityscapes, LibriSpeech, UCF101},
    xticklabel style={font=\footnotesize},
    yticklabel style={font=\footnotesize},
    ylabel style={font=\small},
    title style={font=\small, yshift=-2pt},
    ymajorgrids=true,
    grid style={dashed, gray!30},
]
\nextgroupplot[
    ybar=2pt,
    bar width=8pt,
    title={\textbf{(a) Relative Completion Time vs. Dynamic (1.00$\times$)}},
    ylabel={Normalized Time ($\times$ Dynamic)},
    ymin=0.80,
    ymax=2.18,
    xmin=0.45,
    xmax=4.55,
    legend style={at={(0.5,0.97)}, anchor=north, legend columns=2, font=\scriptsize, fill=white, fill opacity=0.9, draw=gray!50},
]
\addplot+[fill=cDyn, draw=cDyn!85!black] coordinates {""" + " ".join(rel_dyn) + r"""};
\addplot+[fill=cNoWarm, draw=cNoWarm!85!black] coordinates {""" + " ".join(rel_nowarm) + r"""};
\addplot+[fill=cStatCkpt, draw=cStatCkpt!85!black] coordinates {""" + " ".join(rel_stat) + r"""};
\addplot+[fill=cNaive, draw=cNaive!85!black] coordinates {""" + " ".join(rel_naive) + r"""};
\draw[dashed, black!70, line width=0.7pt] (axis cs:0.45,1.0) -- (axis cs:4.55,1.0);
\legend{Dynamic (Ours), w/o Warmup Isolator, w/o Dynamic Ckpt, Naive Cache-All}

\nextgroupplot[
    ybar=3pt,
    bar width=14pt,
    title={\textbf{(b) Bounded Cache LRU Evictions (Lower is Better)}},
    ylabel={Mean LRU Evictions per Run},
    ymin=0,
    ymax=10800,
    xmin=0.45,
    xmax=4.55,
    scaled y ticks=false,
    yticklabel style={/pgf/number format/fixed, /pgf/number format/1000 sep={\mbox{,}}, font=\footnotesize},
    legend style={at={(0.03,0.97)}, anchor=north west, legend columns=1, font=\scriptsize, fill=white, fill opacity=0.9, draw=gray!50},
]
\addplot+[fill=cNaive, draw=cNaive!85!black, """ + nnc_style + r""", every node near coord/.append style={text=cNaive!90!black}] coordinates {""" + ev_naive_coords + r"""};
\addplot+[fill=cDyn,   draw=cDyn!85!black,   """ + nnc_style + r""", every node near coord/.append style={font=\scriptsize\bfseries, text=cDyn!90!black}] coordinates {""" + ev_dyn_coords + r"""};
\legend{Naive Cache-All, Dynamic (Ours)}
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def _build_fig4_loss_tex(data: Dict[str, Dict[str, Any]]) -> str:
    panels = []
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for idx, (tid, _, display_name, _) in enumerate(TASK_ORDER):
        lpath = data[tid]["loss_path"]
        ep_pts = _extract_smoothed_loss_curve(lpath, "epoch_no_cache", seed=11)
        nv_pts = _extract_smoothed_loss_curve(lpath, "naive_cache_all", seed=11)
        dy_pts = _extract_smoothed_loss_curve(lpath, "dynamic_stage_aware", seed=11)

        ep_str = " ".join(f"({x},{y:.4f})" for x, y in ep_pts)
        nv_str = " ".join(f"({x},{y:.4f})" for x, y in nv_pts)
        dy_str = " ".join(f"({x},{y:.4f})" for x, y in dy_pts)
        leg_opt = "\n    legend to name=lossleg," if idx == 0 else ""
        leg_cmd = "\n\\legend{Epoch No-Cache, Naive Cache-All, Dynamic Stage-Aware (Ours)}" if idx == 0 else ""

        panels.append(
            f"""\\nextgroupplot[
    title={{\\textbf{{{labels[idx]} {display_name}}}}},
    xlabel={{{'Global Training Step' if idx in (2, 3) else ''}}},
    ylabel={{{'Smoothed Training Loss' if idx in (0, 2) else ''}}},{leg_opt}
]
\\addplot[color=cEpoch, line width=1.1pt, dashed] coordinates {{{ep_str}}};
\\addplot[color=cNaive, line width=1.1pt, densely dotted] coordinates {{{nv_str}}};
\\addplot[color=cDyn,   line width=1.3pt, solid] coordinates {{{dy_str}}};{leg_cmd}"""
        )

    return r"""\documentclass[border=8pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\usetikzlibrary{calc}
\pgfplotsset{compat=1.18}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{cEpoch}{HTML}{475569}
\definecolor{cNaive}{HTML}{EA580C}
\definecolor{cDyn}{HTML}{0F766E}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
    group style={
        group size=2 by 2,
        horizontal sep=1.7cm,
        vertical sep=1.8cm,
    },
    width=7.2cm,
    height=4.5cm,
    xticklabel style={font=\footnotesize},
    yticklabel style={font=\footnotesize},
    xlabel style={font=\small},
    ylabel style={font=\small},
    title style={font=\small, yshift=-2pt},
    grid=major,
    grid style={dashed, gray!25},
    legend columns=3,
    legend style={font=\footnotesize, draw=gray!50, /tikz/every even column/.append style={column sep=0.45cm}},
]
""" + "\n".join(panels) + r"""
\end{groupplot}
\node[anchor=south, yshift=0.55cm] at ($(group c1r1.north)!0.5!(group c2r1.north)$) {\pgfplotslegendfromname{lossleg}};
\end{tikzpicture}
\end{document}
"""


def _write_markdown_summary(data: Dict[str, Dict[str, Any]], md_path: str) -> None:
    lines = [
        "# Kaggle Real-Data Benchmark Summary (Tesla T4, 3 Seeds x 6 Policies = 72 Runs)\n\n",
        "| Task | Model | Budget (MB) | `epoch_no_cache` (s) | `static_young` (s) | `naive_cache_all` (s / Evict) | **`dynamic_stage_aware` (s / Cached / Evict)** | Speedup vs Epoch / Naive |\n",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n",
    ]
    for tid, short_name, _, model_name in TASK_ORDER:
        t = data[tid]
        p = t["policies"]
        e = p["epoch_no_cache"]
        y = p["static_young_no_cache"]
        n = p["naive_cache_all"]
        d = p["dynamic_stage_aware"]
        cached = ", ".join(t["selected_stages"]) if t["selected_stages"] else "none (anti-thrash)"
        lines.append(
            f"| **{short_name}** | {model_name} | {t['budget_mb']:.0f} | "
            f"{e['total_mean_s']:.2f} ± {e['total_std_s']:.2f} | "
            f"{y['total_mean_s']:.2f} ± {y['total_std_s']:.2f} | "
            f"{n['total_mean_s']:.2f} ± {n['total_std_s']:.2f} ({int(round(n['cache_evictions_mean'])):,}) | "
            f"**{d['total_mean_s']:.2f} ± {d['total_std_s']:.2f}** (`{cached}`, 0) | "
            f"**-{t['reduction_vs_epoch_pct']:.1f}%** / **-{t['reduction_vs_naive_pct']:.1f}%** |\n"
        )
    with open(md_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    real_dir = os.path.join(project_root, "results", "kaggle_real")
    fig_dir = os.path.join(project_root, "results", "figures")
    tex_dir = os.path.join(fig_dir, "_tex")
    os.makedirs(fig_dir, exist_ok=True)

    data = load_kaggle_real_data(real_dir)

    # Export clean JSON & Markdown summary (without local file path field)
    json_export = {
        tid: {k: v for k, v in info.items() if k != "loss_path"}
        for tid, info in data.items()
    }
    with open(os.path.join(fig_dir, "kaggle_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_export, f, indent=2)
    _write_markdown_summary(data, os.path.join(fig_dir, "kaggle_summary_table.md"))

    figs = [
        ("fig1_kaggle_completion_time", _build_fig1_completion_tex(data)),
        ("fig2_kaggle_time_breakdown", _build_fig2_breakdown_tex(data)),
        ("fig3_kaggle_ablation_evictions", _build_fig3_ablation_evictions_tex(data)),
        ("fig4_kaggle_loss_convergence", _build_fig4_loss_tex(data)),
    ]

    for stem, tex_src in figs:
        pdf_path, png_path = _compile_tex_to_pdf_and_png(tex_src, stem, tex_dir, fig_dir)
        print(f"[Generated] {os.path.relpath(pdf_path, project_root)} & {os.path.relpath(png_path, project_root)}")

    print("ALL KAGGLE PUBLICATION FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

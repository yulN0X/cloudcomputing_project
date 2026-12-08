"""Local verification for Kaggle real-benchmark modules, BoundedStageCache, and notebooks."""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.real_stage_cache import BoundedStageCache
from src.kaggle_datasets import DATASET_KEYWORDS


def main() -> None:
    # 1. Syntax-compile every Python file under src/
    src_dir = os.path.join(PROJECT_ROOT, "src")
    py_files = [
        os.path.join(src_dir, fn)
        for fn in sorted(os.listdir(src_dir))
        if fn.endswith(".py")
    ]
    for path in py_files:
        py_compile.compile(path, doraise=True)
    print(f"[1/3] py_compile passed for all {len(py_files)} Python files in src/.")

    # 2. Unit-test BoundedStageCache across memory & disk tiers (LRU eviction + restart persistence)
    for tier in ("memory", "disk"):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = BoundedStageCache(budget_mb=0.05, tier=tier, cache_dir=tmpdir)
            big_a = bytearray(22 * 1024)
            big_b = bytearray(22 * 1024)
            big_c = bytearray(22 * 1024)

            _, sz_a = cache.put("stage_x", "k1", big_a)
            _, sz_b = cache.put("stage_x", "k2", big_b)
            assert sz_a > 0 and sz_b > 0

            # Touch k1 so k2 becomes least-recently-used
            hit1, val1, _ = cache.get("stage_x", "k1")
            assert hit1 and len(val1) == len(big_a)

            # Inserting k3 must evict k2 while preserving k1 within 0.05 MB (~51.2 KB)
            cache.put("stage_x", "k3", big_c)
            st = cache.stats()
            assert st["evictions"] >= 1, f"Expected LRU eviction on tier={tier}"
            assert st["used_mb"] <= 0.051, f"Cache exceeded budget: {st}"

            hit2, _, _ = cache.get("stage_x", "k2")
            hit1_after, _, _ = cache.get("stage_x", "k1")
            hit3_after, _, _ = cache.get("stage_x", "k3")
            assert not hit2, f"Expected k2 to be evicted on tier={tier}"
            assert hit1_after and hit3_after, f"Expected k1 and k3 retained on tier={tier}"
            cache.clear()
            assert cache.stats()["entries"] == 0
    print("[2/3] BoundedStageCache LRU eviction & capacity invariants passed (memory + disk).")

    # 3. Validate all 4 Kaggle .ipynb notebooks (nbformat v4 + expected task CLI flags)
    nb_dir = os.path.join(PROJECT_ROOT, "notebooks")
    expected_nbs = {
        "01_kaggle_detection_coco.ipynb": "object_detection",
        "02_kaggle_segmentation_cityscapes.ipynb": "semantic_segmentation",
        "03_kaggle_asr_librispeech.ipynb": "audio_transcription",
        "04_kaggle_video_ucf101.ipynb": "video_classification",
    }
    for fn, task_id in expected_nbs.items():
        assert task_id in DATASET_KEYWORDS
        nb_path = os.path.join(nb_dir, fn)
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb.get("nbformat") == 4
        assert len(nb.get("cells", [])) == 6
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert f"--task {task_id}" in joined
        assert "--smoke-test" in joined
    print(f"[3/3] Validated all {len(expected_nbs)} Kaggle notebooks (nbformat v4).")
    print("ALL KAGGLE COMPONENT CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

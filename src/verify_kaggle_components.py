"""Local verification for Kaggle real-benchmark modules, BoundedStageCache, datasets, and notebooks."""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.adaptive_runtime import AdaptiveTrainingRuntime
from src.kaggle_benchmark import TASK_DEFAULTS, _run_batch_stages
from src.kaggle_datasets import (
    COCODetectionRealDataset,
    CityscapesRealDataset,
    DATASET_KEYWORDS,
    LibriSpeechRealDataset,
    RECOMMENDED_KAGGLE_DATASETS,
    UCF101RealDataset,
    auto_find_dataset_dir,
)
from src.real_stage_cache import BoundedStageCache


def _touch(path: str, content: str = "") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _test_auto_discovery_and_loaders() -> None:
    # A. Simulate BOTH new 3-level Kaggle mount (/kaggle_input/datasets/<owner>/<slug>/...)
    #    and legacy 1-level mount (/kaggle_input/<slug>/...)
    for layout in ("nested_datasets", "legacy"):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = os.path.join(tmp, "datasets") if layout == "nested_datasets" else tmp

            coco_root = os.path.join(
                prefix, "awsaf49", "coco-2017-dataset", "coco2017"
            ) if layout == "nested_datasets" else os.path.join(prefix, "coco-2017-dataset", "coco2017")
            _touch(
                os.path.join(coco_root, "annotations", "instances_train2017.json"),
                json.dumps(
                    {
                        "images": [{"id": 10, "file_name": "000010.jpg", "width": 640, "height": 480}],
                        "annotations": [
                            {"image_id": 10, "category_id": 3, "iscrowd": 0, "bbox": [10, 10, 50, 50]},
                            {"image_id": 10, "category_id": 999, "iscrowd": 0, "bbox": [10, 10, 50, 50]},
                        ],
                    }
                ),
            )
            _touch(os.path.join(coco_root, "train2017", "000010.jpg"), "fakejpg")

            cs_root = os.path.join(
                prefix, "dansbecker", "cityscapes-image-pairs", "cityscapes_data"
            ) if layout == "nested_datasets" else os.path.join(prefix, "cityscapes-image-pairs", "cityscapes_data")
            _touch(os.path.join(cs_root, "train", "1.jpg"), "fakeimg")
            _touch(os.path.join(cs_root, "train", "2.jpg"), "fakeimg")
            _touch(os.path.join(cs_root, "val", "3.jpg"), "fakeimg")

            ls_root = os.path.join(
                prefix, "pypiahmad", "librispeech-asr-corpus", "LibriSpeech"
            ) if layout == "nested_datasets" else os.path.join(prefix, "librispeech-asr-corpus", "LibriSpeech")
            _touch(
                os.path.join(ls_root, "train-clean-100", "103", "1240", "103-1240.trans.txt"),
                "103-1240-0000 HELLO WORLD\n",
            )
            _touch(
                os.path.join(ls_root, "train-clean-100", "103", "1240", "103-1240-0000.flac"),
                "fakeflac",
            )

            ucf_root = os.path.join(
                prefix, "matthewjansen", "ucf101-action-recognition"
            ) if layout == "nested_datasets" else os.path.join(prefix, "ucf101-action-recognition")
            _touch(
                os.path.join(ucf_root, "train", "ApplyEyeMakeup", "v_ApplyEyeMakeup_g01_c01.avi"),
                "fakeavi",
            )
            _touch(
                os.path.join(ucf_root, "train", "Archery", "v_Archery_g01_c01.avi"),
                "fakeavi",
            )
            _touch(os.path.join(ucf_root, "train.csv"), "clip_name,label\n")

            found_coco = auto_find_dataset_dir("object_detection", search_roots=[tmp])
            assert os.path.abspath(found_coco) == os.path.abspath(coco_root), (layout, found_coco)
            coco_ds = COCODetectionRealDataset(found_coco, max_samples=10)
            assert len(coco_ds) == 1
            assert coco_ds.stage_annotation_parse(0)["labels"] == [3]

            found_cs = auto_find_dataset_dir("semantic_segmentation", search_roots=[tmp])
            assert os.path.abspath(found_cs) == os.path.abspath(cs_root), (layout, found_cs)
            cs_ds = CityscapesRealDataset(found_cs, max_samples=10)
            assert len(cs_ds) == 2 and cs_ds.layout_mode == "paired_side_by_side"

            found_ls = auto_find_dataset_dir("audio_transcription", search_roots=[tmp])
            assert os.path.abspath(found_ls) == os.path.abspath(ls_root), (layout, found_ls)
            ls_ds = LibriSpeechRealDataset(found_ls, max_samples=10, smoke_test=False)
            assert len(ls_ds) == 1 and ls_ds.records[0]["text"] == "hello world"

            found_ucf = auto_find_dataset_dir("video_classification", search_roots=[tmp])
            assert os.path.abspath(found_ucf) == os.path.abspath(ucf_root), (layout, found_ucf)
            ucf_ds = UCF101RealDataset(found_ucf, max_samples=10)
            assert len(ucf_ds) == 2 and ucf_ds.num_classes == 2

    # B. Also verify official Cityscapes & separated Cityscapes folder parsing
    with tempfile.TemporaryDirectory() as tmp_official:
        _touch(os.path.join(tmp_official, "leftImg8bit", "train", "aachen", "aachen_000000_000019_leftImg8bit.png"), "x")
        _touch(os.path.join(tmp_official, "gtFine", "train", "aachen", "aachen_000000_000019_gtFine_labelIds.png"), "x")
        ds_off = CityscapesRealDataset(tmp_official, max_samples=5)
        assert len(ds_off) == 1 and ds_off.layout_mode == "official"

    with tempfile.TemporaryDirectory() as tmp_sep:
        _touch(os.path.join(tmp_sep, "train", "images", "frame_01.png"), "x")
        _touch(os.path.join(tmp_sep, "train", "masks", "frame_01.png"), "x")
        ds_sep = CityscapesRealDataset(tmp_sep, max_samples=5)
        assert len(ds_sep) == 1 and ds_sep.layout_mode in ("separated_color", "separated_label")


def _test_batch_accounting_regression() -> None:
    """Regression test: Epoch-0 cache-hit rollbacks must NEVER inflate compute time or call skipped producers."""
    for ds_cls in (
        COCODetectionRealDataset,
        CityscapesRealDataset,
        LibriSpeechRealDataset,
        UCF101RealDataset,
    ):
        for entry in ds_cls.STAGE_META:
            assert "required_by_model" in entry, f"Missing required_by_model in {ds_cls.__name__}"

    for task_id, cfg in TASK_DEFAULTS.items():
        assert cfg["smoke_budget_mb"] > 0, task_id
        assert cfg["mtbf_s"] > 0, task_id
        assert cfg["max_samples"] > 0 and cfg["cache_budget_mb"] > 0, task_id

    class _MockPipelineDataset:
        STAGE_META = [
            {"name": "label_lookup", "reusable": True, "is_model_compute": False, "required_by_model": True},
            {"name": "raw_decode", "reusable": True, "is_model_compute": False, "required_by_model": False},
            {"name": "heavy_feature", "reusable": True, "is_model_compute": False, "required_by_model": True},
        ]

        def __len__(self) -> int:
            return 4

        def sample_key(self, idx: int) -> str:
            return f"sample_{idx}"

    call_counts = {"label_lookup": 0, "raw_decode": 0, "heavy_feature": 0}

    def _mock_exec(task_id, ds, sname, idx, ctx):
        call_counts[sname] += 1
        if sname == "label_lookup":
            return idx
        if sname == "raw_decode":
            return bytearray(2048)
        return bytearray(4096)

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = BoundedStageCache(budget_mb=10.0, tier="disk", cache_dir=tmpdir)
        ds = _MockPipelineDataset()
        stage_names = [m["name"] for m in ds.STAGE_META]
        measured_epoch_mb = {n: 0.0 for n in stage_names}
        measured_save_ms = {n: 2.0 for n in stage_names}
        measured_load_ms = {n: 1.0 for n in stage_names}

        # Cold step populates cache for heavy_feature only (simulating selective DP caching)
        items, comp_ms, had_miss, hit_cnt, cache_s = _run_batch_stages(
            task_id="mock",
            dataset=ds,
            batch_idx_list=[0, 1, 2, 3],
            stage_cache=cache,
            use_cache=True,
            selected_cached={"heavy_feature"},
            measured_epoch_mb=measured_epoch_mb,
            measured_save_ms=measured_save_ms,
            measured_load_ms=measured_load_ms,
            batch_size=4,
            execute_stage_fn=_mock_exec,
        )
        assert len(items) == 4
        assert call_counts == {"label_lookup": 4, "raw_decode": 4, "heavy_feature": 4}
        assert had_miss["heavy_feature"] and hit_cnt["heavy_feature"] == 0

        # Simulate 20 consecutive Epoch-0 rollbacks hitting cache on all 4 samples
        for _ in range(20):
            items, comp_ms, had_miss, hit_cnt, cache_s = _run_batch_stages(
                task_id="mock",
                dataset=ds,
                batch_idx_list=[0, 1, 2, 3],
                stage_cache=cache,
                use_cache=True,
                selected_cached={"heavy_feature"},
                measured_epoch_mb=measured_epoch_mb,
                measured_save_ms=measured_save_ms,
                measured_load_ms=measured_load_ms,
                batch_size=4,
                execute_stage_fn=_mock_exec,
            )
            assert len(items) == 4
            assert hit_cnt["heavy_feature"] == 4
            assert comp_ms["heavy_feature"] == 0.0, f"Cache hit must report 0 compute ms, got {comp_ms}"
            assert comp_ms["raw_decode"] == 0.0, "Upstream producer must be skipped when consumer hits cache!"
            assert cache_s < 1.0, f"Unexpectedly large cache_s on small rollback batch: {cache_s}"

        # raw_decode & heavy_feature must NEVER have been recomputed during the 20 rollbacks
        assert call_counts["raw_decode"] == 4
        assert call_counts["heavy_feature"] == 4
        assert call_counts["label_lookup"] == 4 + 20 * 4
        cache.clear()


def _test_adaptive_runtime_wrapper() -> None:
    """End-to-end unit test for the public AdaptiveTrainingRuntime wrapper (Layers 1-3 + resume)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "state.json")

        def parse_meta(sample_id: int) -> dict:
            return {"id": sample_id, "tag": "ok"}

        def heavy_stage(sample_id: int, ctx: dict) -> bytearray:
            assert "parse_meta" in ctx
            time.sleep(0.012)  # ~24ms per 2-sample batch -> clearly above 8ms & 6% thresholds
            return bytearray(64 * 1024)

        def random_aug(sample_id: int, ctx: dict) -> int:
            return len(ctx["heavy_stage"]) + sample_id

        def save_fn(path: str, meta: dict) -> None:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta, f)

        def load_fn(path: str) -> dict:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        with AdaptiveTrainingRuntime(
            cache_budget_mb=10.0,
            cache_tier="disk",
            ckpt_path=ckpt_path,
            expected_mtbf_s=60.0,
            warmup_steps=1,
            profile_warmup_steps=3,
            min_relative_share=0.06,
            min_absolute_ms=8.0,
        ) as rt:
            rt.register_stage("parse_meta", parse_meta, reusable=True, required_by_model=False)
            rt.register_stage("heavy_stage", heavy_stage, reusable=True, required_by_model=True)
            rt.register_stage("random_aug", random_aug, reusable=False, required_by_model=True)

            resumed_init, state_init = rt.resume_if_exists(load_fn)
            assert not resumed_init and state_init is None

            total_epochs = 2
            steps_per_epoch = 6
            batch_size = 2
            dataset_n = steps_per_epoch * batch_size

            for ep in range(total_epochs):
                for st in range(steps_per_epoch):
                    batch_ids = [st * batch_size + j for j in range(batch_size)]
                    items = rt.prepare_batch(batch_ids, total_dataset_size=dataset_n)
                    assert len(items) == batch_size
                    rt.after_step(
                        epoch_idx=ep,
                        step_in_epoch=st,
                        total_epochs=total_epochs,
                        steps_per_epoch=steps_per_epoch,
                        model_compute_s=0.020,
                        save_fn=save_fn,
                        connect_s=0.15 if st == 0 else 0.0,
                    )

            summary = rt.summary()
            assert summary["selected_stages"] == ["heavy_stage"], summary
            dec_map = {d["stage_name"]: d for d in summary["decisions"]}
            assert not dec_map["parse_meta"]["accepted"], dec_map["parse_meta"]
            assert not dec_map["random_aug"]["accepted"] and dec_map["random_aug"]["reason"] == "non_reusable"
            assert dec_map["heavy_stage"]["accepted"]
            assert summary["spike_steps_filtered"] >= 2, summary
            assert summary["cache_stats"]["evictions"] == 0, summary
            assert summary["cache_stats"]["hits"] > 0, summary
            assert summary["num_checkpoints"] >= 1, summary
            assert os.path.exists(ckpt_path)

        # Verify clean state restoration on a fresh runtime instance
        with AdaptiveTrainingRuntime(cache_budget_mb=10.0, ckpt_path=ckpt_path) as rt_resume:
            resumed, restored = rt_resume.resume_if_exists(load_fn)
            assert resumed and isinstance(restored, dict)
            assert restored["global_step"] == total_epochs * steps_per_epoch
            assert restored["selected_stages"] == ["heavy_stage"]
            assert rt_resume.summary()["num_resumes"] == 1


def main() -> None:
    # 1. Syntax-compile every Python file under src/ and examples/
    src_dir = os.path.join(PROJECT_ROOT, "src")
    py_files = [
        os.path.join(src_dir, fn)
        for fn in sorted(os.listdir(src_dir))
        if fn.endswith(".py")
    ]
    demo_path = os.path.join(PROJECT_ROOT, "examples", "custom_pipeline_demo.py")
    if os.path.exists(demo_path):
        py_files.append(demo_path)
    for path in py_files:
        py_compile.compile(path, doraise=True)
    print(f"[1/6] py_compile passed for all {len(py_files)} Python files in src/ & examples/.")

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
    print("[2/6] BoundedStageCache LRU eviction & capacity invariants passed (memory + disk).")

    # 3. Unit-test auto_find_dataset_dir (depth-4 Kaggle layout + legacy) & dataset parsers
    _test_auto_discovery_and_loaders()
    print("[3/6] Kaggle dataset depth-4 auto-discovery & multi-layout parsers passed.")

    # 4. Regression test: Epoch-0 rollback cache-hit accounting & downstream producer skipping
    _test_batch_accounting_regression()
    print("[4/6] Batch accounting rollback regression & downstream producer-skip checks passed.")

    # 5. Validate all 4 Kaggle .ipynb notebooks (nbformat v4, repo URL, run_live, calibrated flags)
    nb_dir = os.path.join(PROJECT_ROOT, "notebooks")
    expected_nbs = {
        "01_kaggle_detection_coco.ipynb": ("object_detection", "480", "420", "150"),
        "02_kaggle_segmentation_cityscapes.ipynb": ("semantic_segmentation", "480", "280", "150"),
        "03_kaggle_asr_librispeech.ipynb": ("audio_transcription", "1280", "650", "120"),
        "04_kaggle_video_ucf101.ipynb": ("video_classification", "480", "700", "140"),
    }
    for fn, (task_id, max_s, bud_mb, mtbf) in expected_nbs.items():
        assert task_id in DATASET_KEYWORDS
        nb_path = os.path.join(nb_dir, fn)
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        assert nb.get("nbformat") == 4
        assert len(nb.get("cells", [])) == 6
        cell0 = "".join(nb["cells"][0].get("source", []))
        _, expected_url = RECOMMENDED_KAGGLE_DATASETS[task_id]
        assert expected_url in cell0, f"Missing verified Kaggle URL in {fn}"
        joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "yulN0X/cloudcomputing_project.git" in joined
        assert "run_live(" in joined
        assert "RUN_SMOKE" in joined and "RUN_FULL" in joined
        assert "--data-dir" in joined
        assert f"'--task', '{task_id}'" in joined
        assert f"'--max-samples', '{max_s}'" in joined
        assert f"'--cache-budget-mb', '{bud_mb}'" in joined
        assert f"'--mtbf-s', '{mtbf}'" in joined
        assert "--smoke-test" in joined
    print(f"[5/6] Validated all {len(expected_nbs)} Kaggle notebooks (nbformat v4 + streaming + calibrated).")

    # 6. End-to-end test of framework-agnostic public wrapper AdaptiveTrainingRuntime
    _test_adaptive_runtime_wrapper()
    print("[6/6] Public wrapper AdaptiveTrainingRuntime (Layers 1-3 + atomic resume) passed.")
    print("ALL KAGGLE COMPONENT CHECKS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

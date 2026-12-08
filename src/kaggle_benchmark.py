"""Real-dataset PyTorch benchmark runner for Kaggle GPU execution (Topic 6).

Connects the unmodified 3-layer optimization engine (EpochWarmupIsolator,
FastStageFilter, DPStageCacheOptimizer, DynamicCheckpointScheduler) to four
real multi-gigabyte benchmark datasets and official pretrained models, with
bounded LRU stage caching, durable .pt checkpointing, and paired Poisson
fault-injection restarts.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import time
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Set, Tuple

from .dynamic_optimizer import DPStageCacheOptimizer, DynamicCheckpointScheduler
from .kaggle_datasets import (
    COCODetectionRealDataset,
    CityscapesRealDataset,
    LibriSpeechRealDataset,
    UCF101RealDataset,
    auto_find_dataset_dir,
)
from .models import CachePlan, PipelineStage
from .real_stage_cache import BoundedStageCache
from .simulator import generate_failure_schedule
from .stage_filter import FastStageFilter
from .warmup_isolator import EpochWarmupIsolator


TASK_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "object_detection": {
        "display_name": "Object Detection (MS COCO 2017)",
        "model_label": "Faster R-CNN ResNet50-FPN v2 (Pretrained)",
        "max_samples": 480,
        "batch_size": 4,
        "cache_budget_mb": 420.0,
        "mtbf_s": 150.0,
        "smoke_budget_mb": 80.0,
    },
    "semantic_segmentation": {
        "display_name": "Semantic Segmentation (Cityscapes)",
        "model_label": "DeepLabV3 ResNet50 (Pretrained)",
        "max_samples": 480,
        "batch_size": 4,
        "cache_budget_mb": 280.0,
        "mtbf_s": 150.0,
        "smoke_budget_mb": 50.0,
    },
    "audio_transcription": {
        "display_name": "Audio Transcription / ASR (LibriSpeech)",
        "model_label": "Whisper-Tiny (Pretrained)",
        "max_samples": 1280,
        "batch_size": 8,
        "cache_budget_mb": 650.0,
        "mtbf_s": 120.0,
        "smoke_budget_mb": 36.0,
    },
    "video_classification": {
        "display_name": "Video Action Recognition (UCF101)",
        "model_label": "3D ResNet-18 Kinetics-400 (Pretrained)",
        "max_samples": 480,
        "batch_size": 4,
        "cache_budget_mb": 700.0,
        "mtbf_s": 140.0,
        "smoke_budget_mb": 110.0,
    },
}


def _sync_device(torch_mod, device) -> None:
    if device.type == "cuda":
        torch_mod.cuda.synchronize(device)


def _build_dataset(
    task_id: str, data_dir: str, max_samples: int, smoke_test: bool, seed: int
):
    if task_id == "object_detection":
        return COCODetectionRealDataset(
            data_dir=data_dir, max_samples=max_samples, image_size=512, seed=seed
        )
    if task_id == "semantic_segmentation":
        return CityscapesRealDataset(
            data_dir=data_dir, max_samples=max_samples, height=384, width=768, seed=seed
        )
    if task_id == "audio_transcription":
        return LibriSpeechRealDataset(
            data_dir=data_dir, max_samples=max_samples, smoke_test=smoke_test, seed=seed
        )
    if task_id == "video_classification":
        return UCF101RealDataset(
            data_dir=data_dir, max_samples=max_samples, num_frames=16, frame_size=112, seed=seed
        )
    raise ValueError(f"Unsupported task_id: {task_id}")


def _build_model_and_optimizer(
    task_id: str, dataset: Any, device, torch_mod
) -> Tuple[Any, Any, Any, str]:
    """Instantiate official pretrained model + optimizer + loss helper."""
    nn = torch_mod.nn
    if task_id == "object_detection":
        import torchvision

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights="DEFAULT"
        ).to(device)
        optimizer = torch_mod.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-4,
            momentum=0.9,
            weight_decay=1e-4,
        )
        return model, optimizer, None, "fasterrcnn_resnet50_fpn_v2"

    if task_id == "semantic_segmentation":
        import torchvision

        model = torchvision.models.segmentation.deeplabv3_resnet50(
            weights="DEFAULT"
        )
        model.classifier[4] = nn.Conv2d(256, 19, kernel_size=1)
        if model.aux_classifier is not None:
            model.aux_classifier[4] = nn.Conv2d(256, 19, kernel_size=1)
        model = model.to(device)
        optimizer = torch_mod.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss(ignore_index=255)
        return model, optimizer, criterion, "deeplabv3_resnet50"

    if task_id == "audio_transcription":
        try:
            from transformers import WhisperForConditionalGeneration

            model = WhisperForConditionalGeneration.from_pretrained(
                "openai/whisper-tiny"
            ).to(device)
            optimizer = torch_mod.optim.AdamW(model.parameters(), lr=5e-5)
            return model, optimizer, None, "whisper_tiny"
        except Exception:
            # Fallback if transformers cache/hub unavailable offline
            encoder = nn.Sequential(
                nn.Conv1d(80, 256, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(256, 32, kernel_size=1),
            ).to(device)
            optimizer = torch_mod.optim.AdamW(encoder.parameters(), lr=1e-3)
            ctc = nn.CTCLoss(blank=0, zero_infinity=True)
            return encoder, optimizer, ctc, "conformer_ctc_fallback"

    if task_id == "video_classification":
        import torchvision

        model = torchvision.models.video.r3d_18(weights="DEFAULT")
        model.fc = nn.Linear(model.fc.in_features, dataset.num_classes)
        model = model.to(device)
        optimizer = torch_mod.optim.SGD(
            model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4
        )
        criterion = nn.CrossEntropyLoss()
        return model, optimizer, criterion, "r3d_18_kinetics"

    raise ValueError(f"Unsupported task_id: {task_id}")


def _execute_dataset_stage(task_id: str, dataset: Any, stage_name: str, idx: int, ctx: Dict[str, Any]):
    if task_id == "object_detection":
        if stage_name == "annotation_parse":
            return dataset.stage_annotation_parse(idx)
        if stage_name == "image_decode_resize":
            return dataset.stage_image_decode_resize(idx)
        if stage_name == "bbox_target_prep":
            meta = ctx["annotation_parse"]
            return dataset.stage_bbox_target_prep(idx, meta)
    elif task_id == "semantic_segmentation":
        if stage_name == "class_lut_lookup":
            return dataset.stage_class_lut_lookup(idx)
        if stage_name == "image_decode_resize":
            return dataset.stage_image_decode_resize(idx)
        if stage_name == "mask_decode_quantize":
            meta = ctx["class_lut_lookup"]
            return dataset.stage_mask_decode_quantize(idx, meta)
    elif task_id == "audio_transcription":
        if stage_name == "transcript_tokenize":
            return dataset.stage_transcript_tokenize(idx)
        if stage_name == "audio_decode_resample":
            return dataset.stage_audio_decode_resample(idx)
        if stage_name == "mel_spectrogram_extract":
            wav = ctx["audio_decode_resample"]
            return dataset.stage_mel_spectrogram_extract(idx, wav)
    elif task_id == "video_classification":
        if stage_name == "label_index_lookup":
            return dataset.stage_label_index_lookup(idx)
        if stage_name == "video_decode_frames":
            return dataset.stage_video_decode_frames(idx)
        if stage_name == "clip_resize_normalize":
            frames = ctx["video_decode_frames"]
            return dataset.stage_clip_resize_normalize(idx, frames)
    raise ValueError(f"Unknown stage {stage_name} for task {task_id}")


def _train_model_step(
    task_id: str,
    model_tag: str,
    model: Any,
    optimizer: Any,
    criterion: Any,
    scaler: Any,
    batch_items: List[Dict[str, Any]],
    device,
    torch_mod,
) -> float:
    """Execute one real forward + backward + optimizer step with AMP on CUDA."""
    use_amp = device.type == "cuda"
    model.train()
    optimizer.zero_grad(set_to_none=True)

    with torch_mod.amp.autocast(device_type=device.type, enabled=use_amp):
        if task_id == "object_detection":
            imgs = [
                item["image_decode_resize"].to(device, non_blocking=True).float().div_(255.0)
                for item in batch_items
            ]
            targets = [
                {
                    "boxes": item["bbox_target_prep"]["boxes"].to(device, non_blocking=True),
                    "labels": item["bbox_target_prep"]["labels"].to(device, non_blocking=True),
                }
                for item in batch_items
            ]
            loss_dict = model(imgs, targets)
            loss = sum(loss_dict.values())

        elif task_id == "semantic_segmentation":
            imgs = (
                torch_mod.stack([item["image_decode_resize"] for item in batch_items], dim=0)
                .to(device, non_blocking=True)
                .float()
                .div_(255.0)
            )
            masks = (
                torch_mod.stack([item["mask_decode_quantize"] for item in batch_items], dim=0)
                .to(device, non_blocking=True)
                .long()
            )
            out = model(imgs)["out"]
            loss = criterion(out, masks)

        elif task_id == "audio_transcription":
            mels = [item["mel_spectrogram_extract"].float() for item in batch_items]
            toks = [item["transcript_tokenize"] for item in batch_items]
            if model_tag == "whisper_tiny":
                # Whisper expects [B, 80, 3000]
                padded_mels = []
                for m in mels:
                    if m.shape[-1] < 3000:
                        pad = torch_mod.zeros((m.shape[0], 3000 - m.shape[-1]), dtype=m.dtype)
                        m = torch_mod.cat([m, pad], dim=-1)
                    else:
                        m = m[:, :3000]
                    padded_mels.append(m)
                x = torch_mod.stack(padded_mels, dim=0).to(device, non_blocking=True)
                max_len = max(len(t) for t in toks)
                lbl = torch_mod.full((len(toks), max_len), -100, dtype=torch_mod.long)
                for b, t in enumerate(toks):
                    lbl[b, : len(t)] = torch_mod.tensor(t, dtype=torch_mod.long)
                lbl = lbl.to(device, non_blocking=True)
                loss = model(input_features=x, labels=lbl).loss
            else:
                max_t = max(m.shape[-1] for m in mels)
                x = torch_mod.zeros((len(mels), 80, max_t), dtype=torch_mod.float32)
                for b, m in enumerate(mels):
                    x[b, :, : m.shape[-1]] = m
                x = x.to(device, non_blocking=True)
                logits = model(x).permute(2, 0, 1).log_softmax(dim=2)
                in_len = torch_mod.full((len(mels),), logits.shape[0], dtype=torch_mod.long)
                max_lbl = max(len(t) for t in toks)
                tgt = torch_mod.ones((len(mels), max_lbl), dtype=torch_mod.long)
                tgt_len = torch_mod.tensor([len(t) for t in toks], dtype=torch_mod.long)
                for b, t in enumerate(toks):
                    tgt[b, : len(t)] = torch_mod.tensor(t, dtype=torch_mod.long)
                loss = criterion(logits, tgt, in_len, tgt_len)

        elif task_id == "video_classification":
            clips = (
                torch_mod.stack([item["clip_resize_normalize"] for item in batch_items], dim=0)
                .to(device, non_blocking=True)
                .float()
            )
            labels = torch_mod.tensor(
                [item["label_index_lookup"] for item in batch_items], dtype=torch_mod.long
            ).to(device, non_blocking=True)
            logits = model(clips)
            loss = criterion(logits, labels)
        else:
            raise ValueError(f"Unsupported task: {task_id}")

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    _sync_device(torch_mod, device)
    return float(loss.detach().item())


def _save_real_checkpoint(
    ckpt_path: str,
    model: Any,
    optimizer: Any,
    scaler: Any,
    epoch: int,
    global_step: int,
    torch_mod,
) -> float:
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    tmp_path = ckpt_path + ".tmp"
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "torch_rng": torch_mod.get_rng_state(),
    }
    torch_mod.save(payload, tmp_path)
    with open(tmp_path, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)
    return time.perf_counter() - t0


def _load_real_checkpoint(
    ckpt_path: str,
    task_id: str,
    dataset: Any,
    device,
    torch_mod,
) -> Tuple[Any, Any, Any, str, float]:
    t0 = time.perf_counter()
    model, optimizer, criterion, model_tag = _build_model_and_optimizer(
        task_id, dataset, device, torch_mod
    )
    scaler = torch_mod.amp.GradScaler(device.type, enabled=(device.type == "cuda"))
    if os.path.exists(ckpt_path):
        state = torch_mod.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if "torch_rng" in state:
            torch_mod.set_rng_state(state["torch_rng"].cpu())
    _sync_device(torch_mod, device)
    return model, optimizer, criterion, scaler, model_tag, (time.perf_counter() - t0)


def _run_batch_stages(
    task_id: str,
    dataset: Any,
    batch_idx_list: List[int],
    stage_cache: BoundedStageCache,
    use_cache: bool,
    selected_cached: Set[str],
    measured_epoch_mb: Dict[str, float],
    measured_save_ms: Dict[str, float],
    measured_load_ms: Dict[str, float],
    batch_size: int,
    execute_stage_fn=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, bool], Dict[str, int], float]:
    """Execute or fetch cached dataset stages for one batch with exact real wall-clock accounting.

    Never inflates compute time on cache hits and automatically skips upstream
    non-model stages when all downstream model-required stages hit the cache.
    """
    exec_fn = execute_stage_fn or _execute_dataset_stage
    stage_meta = dataset.STAGE_META
    stage_names = [m["name"] for m in stage_meta]
    required_names = [m["name"] for m in stage_meta if m.get("required_by_model", True)]

    step_stage_compute_ms: Dict[str, float] = {n: 0.0 for n in stage_names}
    stage_had_miss: Dict[str, bool] = {n: False for n in stage_names}
    stage_hit_count: Dict[str, int] = {n: 0 for n in stage_names}
    step_cache_s = 0.0
    batch_items: List[Dict[str, Any]] = []

    for idx in batch_idx_list:
        skey = dataset.sample_key(idx)
        ctx: Dict[str, Any] = {}

        # Pre-check cached model-required stages first so upstream decoders can be skipped on hit
        if use_cache and selected_cached:
            for m in stage_meta:
                sname = m["name"]
                if m.get("required_by_model", True) and sname in selected_cached:
                    hit, cached_val, load_ms = stage_cache.get(sname, skey)
                    if hit:
                        ctx[sname] = cached_val
                        step_cache_s += load_ms / 1000.0
                        stage_hit_count[sname] += 1
                        measured_load_ms[sname] = (
                            0.7 * measured_load_ms[sname] + 0.3 * max(0.3, load_ms * batch_size)
                        )

        if all(rn in ctx for rn in required_names):
            batch_items.append(ctx)
            continue

        for pos, m in enumerate(stage_meta):
            sname = m["name"]
            if sname in ctx:
                continue

            # Skip non-model producer stage if all downstream model-required stages already hit cache
            if not m.get("required_by_model", True):
                downstream_req = [
                    dm["name"] for dm in stage_meta[pos + 1 :] if dm.get("required_by_model", True)
                ]
                if downstream_req and all(dn in ctx for dn in downstream_req):
                    continue

            if use_cache and sname in selected_cached:
                hit, cached_val, load_ms = stage_cache.get(sname, skey)
                if hit:
                    ctx[sname] = cached_val
                    step_cache_s += load_ms / 1000.0
                    stage_hit_count[sname] += 1
                    measured_load_ms[sname] = (
                        0.7 * measured_load_ms[sname] + 0.3 * max(0.3, load_ms * batch_size)
                    )
                    continue

            t0 = time.perf_counter()
            val = exec_fn(task_id, dataset, sname, idx, ctx)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ctx[sname] = val
            step_stage_compute_ms[sname] += dt_ms
            stage_had_miss[sname] = True

            nbytes = 0
            save_ms = 0.0
            if use_cache and sname in selected_cached:
                save_ms, nbytes = stage_cache.put(sname, skey, val)
                step_cache_s += save_ms / 1000.0
            elif measured_epoch_mb[sname] == 0.0:
                t_ser0 = time.perf_counter()
                raw_b = stage_cache._serialize(val)
                ser_ms = (time.perf_counter() - t_ser0) * 1000.0
                nbytes = len(raw_b)
                save_ms = max(0.2, ser_ms)

            if nbytes > 0 and measured_epoch_mb[sname] == 0.0:
                measured_epoch_mb[sname] = (nbytes * len(dataset)) / (1024.0 * 1024.0)
                measured_save_ms[sname] = max(0.5, save_ms * batch_size)
                measured_load_ms[sname] = max(0.3, save_ms * 0.5 * batch_size)

        batch_items.append(ctx)

    return batch_items, step_stage_compute_ms, stage_had_miss, stage_hit_count, step_cache_s


def run_single_real_experiment(
    task_id: str,
    dataset: Any,
    policy: str,
    epochs: int,
    batch_size: int,
    cache_budget_mb: float,
    cache_tier: str,
    mtbf_s: float,
    seed: int,
    ckpt_dir: str,
    cache_dir: str,
    torch_mod,
    device,
) -> Tuple[Dict[str, Any], Optional[CachePlan], List[Dict[str, Any]]]:
    """Execute one complete real PyTorch training run under fault injection."""
    torch_mod.manual_seed(seed)
    if device.type == "cuda":
        torch_mod.cuda.manual_seed_all(seed)

    steps_per_epoch = max(1, len(dataset) // batch_size) if len(dataset) >= batch_size else 1
    total_steps = epochs * steps_per_epoch
    sample_order = list(range(len(dataset)))
    order_rng = random.Random(seed)

    failure_schedule = generate_failure_schedule(
        task_id=task_id,
        regime=f"real_mtbf_{int(mtbf_s)}",
        seed=seed,
        mean_interarrival_s=mtbf_s,
        horizon_s=43200.0,
    )
    fail_idx = 0

    use_cache = policy in {
        "naive_cache_all",
        "dynamic_stage_aware",
        "ablation_no_warmup_isolator",
        "ablation_static_ckpt_interval",
    }
    use_warmup_isolator = policy in {"dynamic_stage_aware", "ablation_static_ckpt_interval"}
    use_dp_cache = policy in {
        "dynamic_stage_aware",
        "ablation_no_warmup_isolator",
        "ablation_static_ckpt_interval",
    }
    use_dynamic_ckpt = policy in {"dynamic_stage_aware", "ablation_no_warmup_isolator"}

    stage_cache = BoundedStageCache(
        budget_mb=cache_budget_mb if use_cache else 0.0,
        tier=cache_tier,
        cache_dir=os.path.join(cache_dir, f"{task_id}_{policy}_s{seed}"),
    )
    ckpt_path = os.path.join(ckpt_dir, f"{task_id}_{policy}_s{seed}.pt")

    model, optimizer, criterion, model_tag = _build_model_and_optimizer(
        task_id, dataset, device, torch_mod
    )
    scaler = torch_mod.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    # Build PipelineStage definitions dynamically from dataset STAGE_META + model compute
    stage_names = [m["name"] for m in dataset.STAGE_META] + ["model_forward_backward"]
    profile_means: Dict[str, float] = {n: 0.0 for n in stage_names}
    profile_counts: Dict[str, int] = {n: 0 for n in stage_names}
    measured_save_ms: Dict[str, float] = {n: 2.0 for n in stage_names}
    measured_load_ms: Dict[str, float] = {n: 1.0 for n in stage_names}
    measured_epoch_mb: Dict[str, float] = {n: 0.0 for n in stage_names}

    isolator = EpochWarmupIsolator(warmup_steps=2, mad_kappa=3.5)
    stage_filter = FastStageFilter(min_relative_share=0.06, min_absolute_ms=8.0)
    dp_opt = DPStageCacheOptimizer(knapsack_step_mb=5.0)
    ckpt_sched = DynamicCheckpointScheduler(
        initial_write_cost_s=1.5,
        initial_restart_cost_s=2.5,
        prior_lambda_per_s=1.0 / max(5.0, mtbf_s),
        prior_weight_s=20.0,
        min_ckpt_overhead_multiple=1.5,
    )

    selected_cached: Set[str] = set()
    if policy == "naive_cache_all":
        selected_cached = {m["name"] for m in dataset.STAGE_META if m["reusable"]}

    active_plan: Optional[CachePlan] = None
    static_young_initialized = False
    ckpt_interval_steps = (
        steps_per_epoch if policy == "epoch_no_cache" else max(2, steps_per_epoch // 2)
    )

    def _recompute_dynamic_ckpt_interval(cur_epoch_idx: int) -> int:
        eff_s = sum(
            (
                (measured_load_ms[m["name"]] / 1000.0)
                if (m["name"] in selected_cached and cur_epoch_idx > 0)
                else (profile_means[m["name"]] / 1000.0)
            )
            for m in dataset.STAGE_META
        ) + (profile_means["model_forward_backward"] / 1000.0)
        raw_s = sum(profile_means.values()) / 1000.0
        interval, _, _ = ckpt_sched.compute_step_interval(
            eff_s, raw_s, steps_per_epoch
        )
        return interval

    connect_init_s = 0.0
    steady_compute_s = 0.0
    cache_io_s = 0.0
    checkpoint_write_s = 0.0
    recovery_replay_s = 0.0
    t_wall_s = 0.0

    since_ckpt_connect_s = 0.0
    since_ckpt_compute_s = 0.0
    since_ckpt_cache_s = 0.0
    last_ckpt_step = 0
    steps_since_ckpt = 0
    num_checkpoints = 0
    num_failures = 0
    post_restart_flag = False
    loss_records: List[Dict[str, Any]] = []
    global_step = 0
    profile_warmup = 4

    print(
        f"  -> Run [{policy}] seed={seed} | steps={total_steps} ({epochs} ep x {steps_per_epoch}) | "
        f"MTBF={mtbf_s:.0f}s | Budget={cache_budget_mb:.0f}MB",
        flush=True,
    )

    while global_step < total_steps:
        epoch_idx = global_step // steps_per_epoch
        step_in_epoch = global_step % steps_per_epoch

        # Deterministic per-epoch sample order
        ep_rng = random.Random(seed * 101 + epoch_idx)
        ep_indices = list(sample_order)
        ep_rng.shuffle(ep_indices)

        start_idx = step_in_epoch * batch_size
        batch_idx_list = ep_indices[start_idx : start_idx + batch_size]
        if not batch_idx_list:
            global_step += 1
            continue

        # Real epoch-start connection/handle re-open overhead
        t_conn0 = time.perf_counter()
        if step_in_epoch == 0 or post_restart_flag:
            dataset.reopen_handles()
            _sync_device(torch_mod, device)
        conn_s = time.perf_counter() - t_conn0

        (
            batch_items,
            step_stage_compute_ms,
            stage_had_miss,
            stage_hit_count,
            step_cache_s,
        ) = _run_batch_stages(
            task_id=task_id,
            dataset=dataset,
            batch_idx_list=batch_idx_list,
            stage_cache=stage_cache,
            use_cache=use_cache,
            selected_cached=selected_cached,
            measured_epoch_mb=measured_epoch_mb,
            measured_save_ms=measured_save_ms,
            measured_load_ms=measured_load_ms,
            batch_size=batch_size,
        )

        t_comp0 = time.perf_counter()
        loss_val = _train_model_step(
            task_id, model_tag, model, optimizer, criterion, scaler, batch_items, device, torch_mod
        )
        model_compute_s = time.perf_counter() - t_comp0
        step_stage_compute_ms["model_forward_backward"] = model_compute_s * 1000.0
        stage_had_miss["model_forward_backward"] = True
        stage_hit_count["model_forward_backward"] = 0

        # Exact real wall-clock step time (only genuinely executed uncached compute + real cache I/O)
        data_compute_s = sum(
            step_stage_compute_ms[m["name"]] for m in dataset.STAGE_META
        ) / 1000.0
        step_compute_s = data_compute_s + model_compute_s
        step_dt_s = conn_s + step_compute_s + step_cache_s

        # Fault-injection check (paired Poisson schedule)
        if fail_idx < len(failure_schedule) and (t_wall_s + step_dt_s) >= failure_schedule[fail_idx]:
            fail_t = failure_schedule[fail_idx]
            fail_idx += 1
            num_failures += 1

            partial_s = max(0.0, fail_t - t_wall_s)
            wasted_s = since_ckpt_connect_s + since_ckpt_compute_s + since_ckpt_cache_s + partial_s
            connect_init_s -= since_ckpt_connect_s
            steady_compute_s -= since_ckpt_compute_s
            cache_io_s -= since_ckpt_cache_s
            since_ckpt_connect_s = 0.0
            since_ckpt_compute_s = 0.0
            since_ckpt_cache_s = 0.0

            # Real process tear-down & restart recovery from durable .pt checkpoint
            del model, optimizer, scaler
            gc.collect()
            if device.type == "cuda":
                torch_mod.cuda.empty_cache()

            model, optimizer, criterion, scaler, model_tag, load_s = _load_real_checkpoint(
                ckpt_path, task_id, dataset, device, torch_mod
            )
            recovery_replay_s += wasted_s + load_s
            t_wall_s = fail_t + load_s
            while fail_idx < len(failure_schedule) and failure_schedule[fail_idx] <= t_wall_s:
                fail_idx += 1

            ckpt_sched.record_active_time(partial_s)
            ckpt_sched.record_failure()
            ckpt_sched.record_recovery(load_s)
            if use_dynamic_ckpt and active_plan is not None:
                ckpt_interval_steps = _recompute_dynamic_ckpt_interval(last_ckpt_step // steps_per_epoch)
            global_step = last_ckpt_step
            steps_since_ckpt = 0
            post_restart_flag = True
            print(
                f"     [Fault #{num_failures}] t={fail_t:.1f}s -> rollback step {last_ckpt_step} "
                f"(reload={load_s:.2f}s, lost={wasted_s:.2f}s)",
                flush=True,
            )
            continue

        # Step succeeded
        t_wall_s += step_dt_s
        connect_init_s += conn_s
        steady_compute_s += step_compute_s
        cache_io_s += step_cache_s
        since_ckpt_connect_s += conn_s
        since_ckpt_compute_s += step_compute_s
        since_ckpt_cache_s += step_cache_s

        loss_records.append(
            {
                "task_id": task_id,
                "policy": policy,
                "seed": seed,
                "epoch": epoch_idx,
                "global_step": global_step,
                "loss": round(loss_val, 5),
            }
        )

        # Layer 1: Warm-up & connection spike isolation
        is_spike = False
        if use_warmup_isolator:
            is_spike, _ = isolator.observe_step(
                step_in_epoch=step_in_epoch,
                total_step_ms=step_dt_s * 1000.0,
                is_post_restart=post_restart_flag,
            )
        post_restart_flag = False
        ckpt_sched.record_active_time(step_dt_s)

        if not is_spike:
            for sname in stage_names:
                # Only update uncached batch compute profile on full-miss batches (prevents drift/blowup)
                if stage_hit_count[sname] == 0 and stage_had_miss[sname]:
                    profile_counts[sname] += 1
                    n = profile_counts[sname]
                    profile_means[sname] += (step_stage_compute_ms[sname] - profile_means[sname]) / n

        # Static Young's formula baseline initialization (computed once, never updated online)
        if (
            not static_young_initialized
            and policy in {"static_young_no_cache", "naive_cache_all", "ablation_static_ckpt_interval"}
            and min(profile_counts.values()) >= profile_warmup
        ):
            raw_s = max(0.05, sum(profile_means.values()) / 1000.0)
            tau_young_s = math.sqrt(2.0 * 2.0 * max(5.0, mtbf_s))
            ckpt_interval_steps = max(2, min(steps_per_epoch, int(round(tau_young_s / raw_s))))
            static_young_initialized = True

        # Layer 2 + Layer 3A optimization once profiled
        if use_dp_cache and min(profile_counts.values()) >= profile_warmup:
            if active_plan is None or step_in_epoch == 2:
                stages_obj = [
                    PipelineStage(
                        name=m["name"],
                        category="io_preprocess",
                        mean_ms=profile_means[m["name"]],
                        std_ms=0.0,
                        save_ms=measured_save_ms[m["name"]],
                        load_ms=measured_load_ms[m["name"]],
                        size_mb=max(1.0, measured_epoch_mb[m["name"]]),
                        reusable=True,
                        is_model_compute=False,
                    )
                    for m in dataset.STAGE_META
                ] + [
                    PipelineStage(
                        name="model_forward_backward",
                        category="model_compute",
                        mean_ms=profile_means["model_forward_backward"],
                        std_ms=0.0,
                        save_ms=0.0,
                        load_ms=0.0,
                        size_mb=0.0,
                        reusable=False,
                        is_model_compute=True,
                    )
                ]
                rem_reuses = max(1, epochs - epoch_idx - 1)
                cands, decs = stage_filter.filter_stages(
                    stages_obj, profile_means, rem_reuses, cache_budget_mb
                )
                active_plan = dp_opt.optimize(cands, decs, cache_budget_mb)
                selected_cached = set(active_plan.selected_stages)

                if use_dynamic_ckpt:
                    ckpt_interval_steps = _recompute_dynamic_ckpt_interval(epoch_idx)

        global_step += 1
        steps_since_ckpt += 1

        if global_step % 50 == 0 and global_step < total_steps:
            print(
                f"     [Progress] step {global_step}/{total_steps} | t={t_wall_s:.1f}s | "
                f"ckpts={num_checkpoints} | faults={num_failures}",
                flush=True,
            )

        is_epoch_end = (global_step % steps_per_epoch) == 0
        should_ckpt = (
            (steps_since_ckpt >= ckpt_interval_steps)
            or (policy == "epoch_no_cache" and is_epoch_end)
            or (global_step == total_steps)
        )
        if should_ckpt:
            write_s = _save_real_checkpoint(
                ckpt_path, model, optimizer, scaler, epoch_idx, global_step, torch_mod
            )
            t_wall_s += write_s
            checkpoint_write_s += write_s
            ckpt_sched.record_active_time(write_s)
            ckpt_sched.record_checkpoint_write(write_s)
            if use_dynamic_ckpt and active_plan is not None:
                ckpt_interval_steps = _recompute_dynamic_ckpt_interval(global_step // steps_per_epoch)
            last_ckpt_step = global_step
            steps_since_ckpt = 0
            since_ckpt_connect_s = 0.0
            since_ckpt_compute_s = 0.0
            since_ckpt_cache_s = 0.0
            num_checkpoints += 1

    cache_stats = stage_cache.stats()
    # Reclaim temporary artifacts so Kaggle disk never fills across runs
    stage_cache.clear()
    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
        except OSError:
            pass
    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch_mod.cuda.empty_cache()

    row = {
        "task_id": task_id,
        "policy": policy,
        "seed": seed,
        "epochs": epochs,
        "total_steps": total_steps,
        "dataset_samples": len(dataset),
        "connect_init_s": round(connect_init_s, 3),
        "steady_compute_s": round(steady_compute_s, 3),
        "cache_io_s": round(cache_io_s, 3),
        "checkpoint_write_s": round(checkpoint_write_s, 3),
        "recovery_replay_s": round(recovery_replay_s, 3),
        "total_completion_s": round(t_wall_s, 3),
        "num_checkpoints": num_checkpoints,
        "num_failures": num_failures,
        "final_ckpt_interval_steps": ckpt_interval_steps,
        "cache_used_mb": cache_stats["used_mb"],
        "cache_budget_mb": cache_budget_mb,
        "cache_hits": cache_stats["hits"],
        "cache_misses": cache_stats["misses"],
        "cache_evictions": cache_stats["evictions"],
        "cached_stages": "|".join(sorted(selected_cached)),
        "spike_steps_filtered": isolator.spike_steps_filtered,
        "final_loss": round(loss_records[-1]["loss"], 5) if loss_records else 0.0,
    }
    print(
        f"     [Done] Total={row['total_completion_s']:.2f}s | Ckpt={row['checkpoint_write_s']:.2f}s | "
        f"Rec={row['recovery_replay_s']:.2f}s | Cached={sorted(selected_cached)} | "
        f"Hits={cache_stats['hits']} Evict={cache_stats['evictions']}",
        flush=True,
    )
    return row, active_plan, loss_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run real-dataset Kaggle PyTorch benchmark for selective caching and dynamic checkpointing."
    )
    parser.add_argument(
        "--task",
        required=True,
        choices=list(TASK_DEFAULTS.keys()),
        help="Benchmark task to run.",
    )
    parser.add_argument("--data-dir", default="auto", help="Dataset directory or 'auto'.")
    parser.add_argument(
        "--output-dir",
        default="/kaggle/working/results" if os.path.isdir("/kaggle/working") else "results/kaggle_real",
        help="Directory for CSV/JSON outputs.",
    )
    parser.add_argument("--cache-tier", choices=["disk", "memory"], default="disk")
    parser.add_argument("--cache-budget-mb", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--mtbf-s", type=float, default=None)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=[
            "epoch_no_cache",
            "static_young_no_cache",
            "naive_cache_all",
            "dynamic_stage_aware",
        ],
    )
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Fast ~2-minute verification run (64 samples, 2 epochs, 1 seed).",
    )
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for kaggle_benchmark.py. Run this on Kaggle GPU or install requirements.txt."
        ) from exc

    cfg = TASK_DEFAULTS[args.task]
    max_samples = args.max_samples or cfg["max_samples"]
    batch_size = args.batch_size or cfg["batch_size"]
    budget_mb = args.cache_budget_mb or cfg["cache_budget_mb"]
    epochs = args.epochs
    seeds = args.seeds
    mtbf_s = args.mtbf_s or cfg["mtbf_s"]
    policies = list(args.policies)

    if args.include_ablations:
        for abl in ["ablation_no_warmup_isolator", "ablation_static_ckpt_interval"]:
            if abl not in policies:
                policies.append(abl)

    if args.smoke_test:
        max_samples = min(64, max_samples)
        epochs = 2
        seeds = [seeds[0]]
        mtbf_s = 25.0
        budget_mb = cfg["smoke_budget_mb"]
        policies = ["epoch_no_cache", "naive_cache_all", "dynamic_stage_aware"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = auto_find_dataset_dir(args.task, args.data_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_dir = "/tmp/tcc_ckpts"
    cache_dir = "/tmp/tcc_stage_cache"

    print("=" * 78, flush=True)
    print(f"KAGGLE REAL-DATA BENCHMARK: {cfg['display_name']}", flush=True)
    print(f"Model: {cfg['model_label']} | Device: {device} | Data: {data_dir}", flush=True)
    print(
        f"Config: samples={max_samples}, batch={batch_size}, epochs={epochs}, "
        f"seeds={seeds}, MTBF={mtbf_s}s, cache={args.cache_tier} ({budget_mb:.0f} MB)",
        flush=True,
    )
    print("=" * 78, flush=True)

    dataset = _build_dataset(
        args.task, data_dir, max_samples=max_samples, smoke_test=args.smoke_test, seed=seeds[0]
    )
    layout_info = f" | layout={dataset.layout_mode}" if hasattr(dataset, "layout_mode") else ""
    print(f"[Dataset Ready] Loaded {len(dataset)} real samples{layout_info}.", flush=True)

    all_rows: List[Dict[str, Any]] = []
    all_losses: List[Dict[str, Any]] = []
    decision_snapshot: Optional[Dict[str, Any]] = None

    for pol in policies:
        for sd in seeds:
            row, plan, losses = run_single_real_experiment(
                task_id=args.task,
                dataset=dataset,
                policy=pol,
                epochs=epochs,
                batch_size=batch_size,
                cache_budget_mb=budget_mb,
                cache_tier=args.cache_tier,
                mtbf_s=mtbf_s,
                seed=sd,
                ckpt_dir=ckpt_dir,
                cache_dir=cache_dir,
                torch_mod=torch,
                device=device,
            )
            all_rows.append(row)
            all_losses.extend(losses)
            if pol == "dynamic_stage_aware" and sd == seeds[0] and plan is not None:
                decision_snapshot = {
                    "task_id": args.task,
                    "budget_mb": budget_mb,
                    "used_budget_mb": plan.used_budget_mb,
                    "dp_runtime_ms": round(plan.dp_runtime_ms, 4),
                    "selected_stages": plan.selected_stages,
                    "decisions": [d.__dict__ for d in plan.decisions],
                }

    # Write CSV & JSON outputs
    res_csv = os.path.join(args.output_dir, f"results_{args.task}.csv")
    with open(res_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    loss_csv = os.path.join(args.output_dir, f"loss_curve_{args.task}.csv")
    if all_losses:
        with open(loss_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_losses[0].keys()))
            writer.writeheader()
            writer.writerows(all_losses)

    if decision_snapshot is not None:
        with open(
            os.path.join(args.output_dir, f"stage_decisions_{args.task}.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(decision_snapshot, f, indent=2)

    summary: Dict[str, Any] = {"task_id": args.task, "policies": {}}
    print("\n" + "=" * 78, flush=True)
    print(f"RINGKASAN HASIL NYATA ({args.task}):", flush=True)
    for pol in policies:
        sub = [r for r in all_rows if r["policy"] == pol]
        vals = [r["total_completion_s"] for r in sub]
        m_val = mean(vals)
        s_val = stdev(vals) if len(vals) > 1 else 0.0
        summary["policies"][pol] = {
            "total_completion_s": {"mean": round(m_val, 3), "std": round(s_val, 3)},
            "checkpoint_write_s": round(mean([r["checkpoint_write_s"] for r in sub]), 3),
            "recovery_replay_s": round(mean([r["recovery_replay_s"] for r in sub]), 3),
            "cache_io_s": round(mean([r["cache_io_s"] for r in sub]), 3),
            "cache_hits_mean": round(mean([r["cache_hits"] for r in sub]), 1),
            "cache_evictions_mean": round(mean([r["cache_evictions"] for r in sub]), 1),
        }
        print(
            f"  {pol:<28s}: {m_val:7.2f} +/- {s_val:5.2f}s | "
            f"Ckpt={summary['policies'][pol]['checkpoint_write_s']:5.2f}s | "
            f"Rec={summary['policies'][pol]['recovery_replay_s']:6.2f}s | "
            f"Evict={summary['policies'][pol]['cache_evictions_mean']}",
            flush=True,
        )

    with open(
        os.path.join(args.output_dir, f"summary_{args.task}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()

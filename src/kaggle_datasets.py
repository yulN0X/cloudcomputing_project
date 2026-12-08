"""Auto-discovering real benchmark dataset loaders for Kaggle GPU execution.

Supports four published multi-gigabyte benchmark datasets with explicit,
independently cacheable pipeline stages:
1. MS COCO 2017 (Object Detection)
2. Cityscapes (Semantic Segmentation)
3. LibriSpeech (Audio Transcription / ASR)
4. UCF101 (Video Action Recognition - Generalization Task)
"""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple


DATASET_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "object_detection": ("coco", "coco-2017", "coco2017"),
    "semantic_segmentation": ("cityscapes", "cityscape"),
    "audio_transcription": ("librispeech", "speech", "asr"),
    "video_classification": ("ucf101", "ucf-101", "action-recognition"),
}

RECOMMENDED_KAGGLE_DATASETS: Dict[str, Tuple[str, str]] = {
    "object_detection": (
        "awsaf49/coco-2017-dataset",
        "https://www.kaggle.com/datasets/awsaf49/coco-2017-dataset",
    ),
    "semantic_segmentation": (
        "dansbecker/cityscapes-image-pairs",
        "https://www.kaggle.com/datasets/dansbecker/cityscapes-image-pairs",
    ),
    "audio_transcription": (
        "pypiahmad/librispeech-asr-corpus",
        "https://www.kaggle.com/datasets/pypiahmad/librispeech-asr-corpus",
    ),
    "video_classification": (
        "matthewjansen/ucf101-action-recognition",
        "https://www.kaggle.com/datasets/matthewjansen/ucf101-action-recognition",
    ),
}


def _has_ucf_avi_children(train_dir: str) -> bool:
    """Return True when train_dir contains class subfolders holding .avi/.mp4/.mkv clips."""
    if not os.path.isdir(train_dir):
        return False
    try:
        children = os.listdir(train_dir)
    except OSError:
        return False
    for child in children[:25]:
        cpath = os.path.join(train_dir, child)
        if not os.path.isdir(cpath):
            continue
        try:
            for fn in os.listdir(cpath)[:10]:
                if fn.lower().endswith((".avi", ".mp4", ".mkv")):
                    return True
        except OSError:
            continue
    return False


def auto_find_dataset_dir(
    task_id: str,
    explicit_dir: Optional[str] = None,
    search_roots: Optional[List[str]] = None,
) -> str:
    """Locate dataset directory automatically under /kaggle/input (depth <= 4) or explicit path."""
    if explicit_dir and explicit_dir != "auto":
        if not os.path.exists(explicit_dir):
            raise FileNotFoundError(f"Explicit --data-dir not found: {explicit_dir}")
        return explicit_dir

    roots = (
        search_roots
        if search_roots is not None
        else ["/kaggle/input", os.path.expanduser("~/datasets"), "./data"]
    )
    keywords = DATASET_KEYWORDS.get(task_id, (task_id,))
    candidates: List[Tuple[int, int, str]] = []  # (score, -depth, path)

    for root in roots:
        if not os.path.isdir(root):
            continue
        root_norm = os.path.normpath(root)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            dir_set = set(dirnames)
            file_set = set(filenames)
            rel = os.path.relpath(dirpath, root_norm)
            depth = 0 if rel == "." else rel.count(os.sep) + 1
            if depth >= 4:
                dirnames[:] = []

            base = os.path.basename(os.path.normpath(dirpath))
            base_low = base.lower()
            path_low = dirpath.lower()

            if task_id == "object_detection":
                if "annotations" in dir_set and ("train2017" in dir_set or "val2017" in dir_set):
                    candidates.append((110, -depth, dirpath))
                elif "coco2017" in dir_set:
                    candidates.append((105, -(depth + 1), os.path.join(dirpath, "coco2017")))
                elif "instances_train2017.json" in file_set or "instances_val2017.json" in file_set:
                    cand = os.path.dirname(dirpath) if base_low == "annotations" else dirpath
                    cand_depth = max(0, depth - 1) if base_low == "annotations" else depth
                    candidates.append((100, -cand_depth, cand))

            elif task_id == "semantic_segmentation":
                if "leftImg8bit" in dir_set and "gtFine" in dir_set:
                    candidates.append((110, -depth, dirpath))
                elif base_low == "cityscapes_data" and "train" in dir_set:
                    candidates.append((108, -depth, dirpath))
                elif "train" in dir_set and any(kw in path_low for kw in ("cityscapes", "cityscape")):
                    candidates.append((105, -depth, dirpath))

            elif task_id == "audio_transcription":
                if any(
                    marker in dir_set
                    for marker in ("train-clean-100", "train-clean-360", "dev-clean", "test-clean")
                ):
                    candidates.append((110, -depth, dirpath))
                elif "LibriSpeech" in dir_set:
                    candidates.append((105, -(depth + 1), os.path.join(dirpath, "LibriSpeech")))
                elif any(fn.endswith(".trans.txt") for fn in filenames):
                    candidates.append((100, -depth, dirpath))

            elif task_id == "video_classification":
                has_splits = any(s in dir_set for s in ("validation", "val", "test")) or (
                    "train.csv" in file_set
                )
                if (
                    "train" in dir_set
                    and has_splits
                    and any(kw in path_low for kw in ("ucf101", "ucf-101", "action-recognition", "ucf"))
                ):
                    candidates.append((110, -depth, dirpath))
                elif "train" in dir_set and _has_ucf_avi_children(os.path.join(dirpath, "train")):
                    candidates.append((105, -depth, dirpath))

            # Fallback folder-name keyword match (ignoring root itself and 'datasets' container)
            if (
                os.path.normpath(dirpath) != root_norm
                and base_low != "datasets"
                and any(kw in base_low for kw in keywords)
            ):
                candidates.append((50, -depth, dirpath))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return candidates[0][2]

    if task_id == "audio_transcription":
        # LibriSpeech supports automatic fallback download via torchaudio
        return "/tmp/librispeech_dl"

    slug, url = RECOMMENDED_KAGGLE_DATASETS.get(task_id, ("<owner>/<dataset>", "https://www.kaggle.com/datasets"))
    raise FileNotFoundError(
        f"Could not auto-detect dataset for '{task_id}' under {roots}. "
        f"Attach '{slug}' ({url}) via Kaggle '+ Add Input' or pass --data-dir."
    )


def _find_first_file(root: str, target_names: Tuple[str, ...]) -> Optional[str]:
    """Find first file matching target_names, strictly honoring target_names priority order."""
    best_rank: Optional[int] = None
    best_path: Optional[str] = None
    rank_map = {name: i for i, name in enumerate(target_names)}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            if fn in rank_map:
                rank = rank_map[fn]
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_path = os.path.join(dirpath, fn)
                    if best_rank == 0:
                        return best_path
    return best_path


def _find_first_dir(root: str, target_names: Tuple[str, ...]) -> Optional[str]:
    """Find first directory matching target_names, strictly honoring target_names priority order."""
    best_rank: Optional[int] = None
    best_path: Optional[str] = None
    rank_map = {name: i for i, name in enumerate(target_names)}
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        for dn in dirnames:
            if dn in rank_map:
                rank = rank_map[dn]
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_path = os.path.join(dirpath, dn)
                    if best_rank == 0:
                        return best_path
    return best_path


class COCODetectionRealDataset:
    """MS COCO 2017 real object detection loader with separable stages."""

    STAGE_META = [
        {"name": "annotation_parse", "reusable": True, "is_model_compute": False, "required_by_model": False},
        {"name": "image_decode_resize", "reusable": True, "is_model_compute": False, "required_by_model": True},
        {"name": "bbox_target_prep", "reusable": True, "is_model_compute": False, "required_by_model": True},
    ]

    def __init__(
        self,
        data_dir: str,
        max_samples: int = 4000,
        image_size: int = 512,
        seed: int = 11,
    ) -> None:
        self.data_dir = data_dir
        self.image_size = image_size

        ann_path = _find_first_file(
            data_dir, ("instances_train2017.json", "instances_val2017.json")
        )
        if ann_path is None:
            raise FileNotFoundError(
                f"No COCO instances_train2017.json or instances_val2017.json found in {data_dir}"
            )
        prefer_val = "val2017" in os.path.basename(ann_path)
        img_dir = _find_first_dir(
            data_dir,
            ("val2017", "train2017") if prefer_val else ("train2017", "val2017"),
        )
        if img_dir is None:
            raise FileNotFoundError(f"No COCO train2017/val2017 folder found in {data_dir}")
        self.img_dir = img_dir
        self.ann_path = ann_path
        self.layout_mode = f"coco_{'val2017' if prefer_val else 'train2017'}"

        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            cat_id = int(ann.get("category_id", 0))
            if not (1 <= cat_id <= 90):
                continue
            bbox = ann.get("bbox", [0, 0, 0, 0])
            if bbox[2] >= 4.0 and bbox[3] >= 4.0:
                anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        valid_records: List[Dict[str, Any]] = []
        for img_info in coco.get("images", []):
            img_id = int(img_info["id"])
            if img_id not in anns_by_img:
                continue
            fpath = os.path.join(self.img_dir, img_info["file_name"])
            if os.path.exists(fpath):
                valid_records.append(
                    {
                        "image_id": img_id,
                        "path": fpath,
                        "width": float(img_info["width"]),
                        "height": float(img_info["height"]),
                        "raw_anns": anns_by_img[img_id],
                    }
                )

        rng = random.Random(seed)
        rng.shuffle(valid_records)
        self.records = valid_records[:max_samples]
        if not self.records:
            raise RuntimeError(f"Zero valid annotated images discovered in {data_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def sample_key(self, idx: int) -> str:
        return str(self.records[idx]["image_id"])

    def reopen_handles(self) -> None:
        """Re-stat annotation metadata at epoch boundaries (triggers real I/O handshake)."""
        if os.path.exists(self.ann_path):
            _ = os.stat(self.ann_path)

    def stage_annotation_parse(self, idx: int) -> Dict[str, Any]:
        """Short metadata stage: extract raw bounding boxes and labels."""
        rec = self.records[idx]
        return {
            "boxes": [a["bbox"] for a in rec["raw_anns"]],
            "labels": [int(a["category_id"]) for a in rec["raw_anns"]],
            "orig_w": rec["width"],
            "orig_h": rec["height"],
        }

    def stage_image_decode_resize(self, idx: int):
        """Long I/O + CPU stage: decode JPEG and resize RGB tensor (compact uint8)."""
        import numpy as np
        import torch
        from PIL import Image

        path = self.records[idx]["path"]
        with Image.open(path) as im:
            im = im.convert("RGB").resize(
                (self.image_size, self.image_size), Image.BILINEAR
            )
            arr = np.asarray(im, dtype=np.uint8).copy()
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def stage_bbox_target_prep(self, idx: int, parsed_meta: Dict[str, Any]) -> Dict[str, Any]:
        """Preprocess stage: scale [x, y, w, h] boxes to [x1, y1, x2, y2] tensors."""
        import torch

        sx = self.image_size / max(1.0, parsed_meta["orig_w"])
        sy = self.image_size / max(1.0, parsed_meta["orig_h"])
        boxes = []
        labels = []
        for (x, y, w, h), lbl in zip(parsed_meta["boxes"], parsed_meta["labels"]):
            x1 = max(0.0, min(float(self.image_size - 2), x * sx))
            y1 = max(0.0, min(float(self.image_size - 2), y * sy))
            x2 = max(x1 + 1.0, min(float(self.image_size), (x + w) * sx))
            y2 = max(y1 + 1.0, min(float(self.image_size), (y + h) * sy))
            boxes.append([x1, y1, x2, y2])
            labels.append(lbl)
        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }


# 19 standard Cityscapes palette RGB colors (classes 0..18) for color-mask quantization
_CITYSCAPES_PALETTE = [
    (128, 64, 128),   # road
    (244, 35, 232),   # sidewalk
    (70, 70, 70),     # building
    (102, 102, 156),  # wall
    (190, 153, 153),  # fence
    (153, 153, 153),  # pole
    (250, 170, 30),   # traffic light
    (220, 220, 0),    # traffic sign
    (107, 142, 35),   # vegetation
    (152, 251, 152),  # terrain
    (70, 130, 180),   # sky
    (220, 20, 60),    # person
    (255, 0, 0),      # rider
    (0, 0, 142),      # car
    (0, 0, 70),       # truck
    (0, 60, 100),     # bus
    (0, 80, 100),     # train
    (0, 0, 230),      # motorcycle
    (119, 11, 32),    # bicycle
]


def _quantize_rgb_mask(mask_rgb_pil, target_w: int, target_h: int):
    """Quantize a PIL RGB segmentation mask into Cityscapes 19 trainId classes (0..18)."""
    import numpy as np
    import torch
    from PIL import Image

    mask_rgb = mask_rgb_pil.convert("RGB").resize((target_w, target_h), Image.NEAREST)
    arr = np.asarray(mask_rgb, dtype=np.int32)
    palette = np.array(_CITYSCAPES_PALETTE, dtype=np.int32)  # [19, 3]
    diff = arr[:, :, None, :] - palette[None, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    train_ids = np.argmin(dist2, axis=-1).astype(np.uint8)
    return torch.from_numpy(train_ids)


class CityscapesRealDataset:
    """Cityscapes real semantic segmentation loader (official, separated, or Pix2Pix paired)."""

    STAGE_META = [
        {"name": "class_lut_lookup", "reusable": True, "is_model_compute": False, "required_by_model": False},
        {"name": "image_decode_resize", "reusable": True, "is_model_compute": False, "required_by_model": True},
        {"name": "mask_decode_quantize", "reusable": True, "is_model_compute": False, "required_by_model": True},
    ]

    def __init__(
        self,
        data_dir: str,
        max_samples: int = 2500,
        height: int = 384,
        width: int = 768,
        seed: int = 11,
    ) -> None:
        self.data_dir = data_dir
        self.height = height
        self.width = width
        self.records: List[Dict[str, Any]] = []

        # Layout A: Official Cityscapes (leftImg8bit + gtFine labelIds or color fallback)
        left_dir = _find_first_dir(data_dir, ("leftImg8bit",))
        gt_dir = _find_first_dir(data_dir, ("gtFine",))
        if left_dir and gt_dir:
            for split in ("train", "val"):
                split_left = os.path.join(left_dir, split)
                split_gt = os.path.join(gt_dir, split)
                if not os.path.isdir(split_left) or not os.path.isdir(split_gt):
                    continue
                for dirpath, dirnames, filenames in os.walk(split_left):
                    dirnames.sort()
                    rel = os.path.relpath(dirpath, split_left)
                    for fn in sorted(filenames):
                        if fn.endswith("_leftImg8bit.png"):
                            stem = fn[: -len("_leftImg8bit.png")]
                            label_path = os.path.join(split_gt, rel, f"{stem}_gtFine_labelIds.png")
                            color_path = os.path.join(split_gt, rel, f"{stem}_gtFine_color.png")
                            if os.path.exists(label_path):
                                self.records.append(
                                    {
                                        "id": stem,
                                        "mode": "official",
                                        "img_path": os.path.join(dirpath, fn),
                                        "mask_path": label_path,
                                    }
                                )
                            elif os.path.exists(color_path):
                                self.records.append(
                                    {
                                        "id": stem,
                                        "mode": "official_color",
                                        "img_path": os.path.join(dirpath, fn),
                                        "mask_path": color_path,
                                    }
                                )

        # Layout B: Separated images/ + masks/ directories (e.g. shuvoalok/cityscapes)
        if not self.records:
            train_root = _find_first_dir(data_dir, ("train", "Train")) or data_dir
            img_sub = _find_first_dir(train_root, ("images", "image", "img", "imgs"))
            mask_sub = _find_first_dir(train_root, ("masks", "mask", "labels", "label"))
            if img_sub is None or mask_sub is None:
                img_sub = _find_first_dir(data_dir, ("images", "image", "img", "imgs"))
                mask_sub = _find_first_dir(data_dir, ("masks", "mask", "labels", "label"))
            if img_sub and mask_sub and os.path.abspath(img_sub) != os.path.abspath(mask_sub):
                mask_by_stem: Dict[str, str] = {}
                for dirpath, dirnames, filenames in os.walk(mask_sub):
                    dirnames.sort()
                    for fn in sorted(filenames):
                        if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                            mask_by_stem[os.path.splitext(fn)[0]] = os.path.join(dirpath, fn)
                for dirpath, dirnames, filenames in os.walk(img_sub):
                    dirnames.sort()
                    for fn in sorted(filenames):
                        if fn.lower().endswith((".png", ".jpg", ".jpeg")):
                            stem = os.path.splitext(fn)[0]
                            mpath = mask_by_stem.get(stem)
                            if mpath is None:
                                continue
                            mode = "separated_color"
                            try:
                                from PIL import Image

                                with Image.open(mpath) as probe:
                                    if probe.mode in ("L", "P", "I", "1"):
                                        mode = "separated_label"
                            except Exception:
                                mode = "separated_color"
                            self.records.append(
                                {
                                    "id": f"{stem}_{len(self.records)}",
                                    "mode": mode,
                                    "img_path": os.path.join(dirpath, fn),
                                    "mask_path": mpath,
                                }
                            )

        # Layout C: Side-by-side paired RGB+mask images (dansbecker/cityscapes-image-pairs, balraj98)
        if not self.records:
            cs_data_dir = _find_first_dir(data_dir, ("cityscapes_data",))
            search_base = cs_data_dir or data_dir
            paired_dir = _find_first_dir(search_base, ("train", "val")) or search_base
            for dirpath, dirnames, filenames in os.walk(paired_dir):
                dirnames.sort()
                for fn in sorted(filenames):
                    if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                        self.records.append(
                            {
                                "id": os.path.splitext(fn)[0] + f"_{len(self.records)}",
                                "mode": "paired_side_by_side",
                                "img_path": os.path.join(dirpath, fn),
                                "mask_path": os.path.join(dirpath, fn),
                            }
                        )

        rng = random.Random(seed)
        rng.shuffle(self.records)
        self.records = self.records[:max_samples]
        if not self.records:
            raise RuntimeError(f"Zero Cityscapes images discovered in {data_dir}")
        self.layout_mode = self.records[0]["mode"]

        # Standard Cityscapes labelId -> trainId (0..18, 255 ignore)
        self._id_to_trainid = {
            7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
            23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
        }

    def __len__(self) -> int:
        return len(self.records)

    def sample_key(self, idx: int) -> str:
        return str(self.records[idx]["id"])

    def reopen_handles(self) -> None:
        if self.records:
            _ = os.stat(self.records[0]["img_path"])

    def stage_class_lut_lookup(self, idx: int) -> Dict[str, Any]:
        """Short metadata stage: return class mapping and ignore index."""
        return {"num_classes": 19, "ignore_index": 255, "mode": self.records[idx]["mode"]}

    def stage_image_decode_resize(self, idx: int):
        """Long I/O + CPU stage: decode RGB photo and resize (compact uint8)."""
        import numpy as np
        import torch
        from PIL import Image

        rec = self.records[idx]
        with Image.open(rec["img_path"]) as im:
            im = im.convert("RGB")
            if rec["mode"] == "paired_side_by_side":
                w, h = im.size
                im = im.crop((0, 0, w // 2, h))
            im = im.resize((self.width, self.height), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8).copy()
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def stage_mask_decode_quantize(self, idx: int, meta: Dict[str, Any]):
        """Long CPU stage: decode pixel mask and map/quantize to 19 trainIds (compact uint8)."""
        import numpy as np
        import torch
        from PIL import Image

        rec = self.records[idx]
        mode = rec["mode"]
        if mode == "official":
            with Image.open(rec["mask_path"]) as m:
                m = m.resize((self.width, self.height), Image.NEAREST)
                raw = np.asarray(m, dtype=np.int64)
            out = np.full_like(raw, 255, dtype=np.uint8)
            for k, v in self._id_to_trainid.items():
                out[raw == k] = v
            return torch.from_numpy(out)

        if mode == "separated_label":
            with Image.open(rec["mask_path"]) as m:
                m = m.resize((self.width, self.height), Image.NEAREST)
                raw = np.asarray(m, dtype=np.int64)
            # Support masks already encoded as 0..18 OR raw Cityscapes labelIds (7..33)
            if int(raw.max()) <= 18:
                out = np.where((raw >= 0) & (raw <= 18), raw, 255).astype(np.uint8)
            else:
                out = np.full_like(raw, 255, dtype=np.uint8)
                for k, v in self._id_to_trainid.items():
                    out[raw == k] = v
            return torch.from_numpy(out)

        with Image.open(rec["mask_path"]) as im:
            if mode == "paired_side_by_side":
                w, h = im.size
                im = im.crop((w // 2, 0, w, h))
            return _quantize_rgb_mask(im, self.width, self.height)


def _scan_librispeech_dir(
    root_dir: str,
    limit: int,
    smoke_test: bool,
) -> List[Dict[str, str]]:
    """Scan LibriSpeech tree prioritizing clean splits and stopping early once limit is reached."""
    if not os.path.isdir(root_dir):
        return []

    split_priority = (
        ("dev-clean", "test-clean", "train-clean-100", "train-clean-360")
        if smoke_test
        else ("train-clean-100", "train-clean-360", "dev-clean", "test-clean")
    )
    scan_roots: List[str] = []
    seen_roots: set[str] = set()
    for split_name in split_priority:
        cand = _find_first_dir(root_dir, (split_name,))
        if cand and os.path.abspath(cand) not in seen_roots:
            scan_roots.append(cand)
            seen_roots.add(os.path.abspath(cand))
    if os.path.abspath(root_dir) not in seen_roots:
        scan_roots.append(root_dir)

    records: List[Dict[str, str]] = []
    seen_ids: set[str] = set()

    for sroot in scan_roots:
        for dirpath, dirnames, filenames in os.walk(sroot):
            dirnames.sort()
            trans_files = [fn for fn in sorted(filenames) if fn.endswith(".trans.txt")]
            if not trans_files:
                continue
            transcripts: Dict[str, str] = {}
            for tf_name in trans_files:
                with open(os.path.join(dirpath, tf_name), "r", encoding="utf-8") as tf:
                    for line in tf:
                        parts = line.strip().split(" ", 1)
                        if len(parts) == 2:
                            transcripts[parts[0]] = parts[1].strip().lower()
            for fn in sorted(filenames):
                if fn.lower().endswith((".flac", ".wav")):
                    utt_id = os.path.splitext(fn)[0]
                    if utt_id in transcripts and utt_id not in seen_ids:
                        seen_ids.add(utt_id)
                        records.append(
                            {
                                "id": utt_id,
                                "audio_path": os.path.join(dirpath, fn),
                                "text": transcripts[utt_id],
                            }
                        )
                        if len(records) >= limit:
                            return records
    return records


class LibriSpeechRealDataset:
    """LibriSpeech real ASR dataset loader with explicit Mel-spectrogram stage."""

    STAGE_META = [
        {"name": "transcript_tokenize", "reusable": True, "is_model_compute": False, "required_by_model": True},
        {"name": "audio_decode_resample", "reusable": True, "is_model_compute": False, "required_by_model": False},
        {"name": "mel_spectrogram_extract", "reusable": True, "is_model_compute": False, "required_by_model": True},
    ]

    def __init__(
        self,
        data_dir: str,
        max_samples: int = 4000,
        smoke_test: bool = False,
        seed: int = 11,
    ) -> None:
        self.data_dir = data_dir
        self.sample_rate = 16000
        self.max_audio_samples = 16000 * 12  # 12s cap for clean batching on T4
        scan_limit = max(max_samples * 2, 200)
        self.records = _scan_librispeech_dir(data_dir, limit=scan_limit, smoke_test=smoke_test)
        self.layout_mode = "kaggle_mounted_librispeech" if self.records else "openslr_fallback"

        # Fallback: official OpenSLR download via torchaudio if local mirror has no .trans.txt
        if not self.records:
            import torchaudio

            dl_root = "/tmp/librispeech_dl"
            os.makedirs(dl_root, exist_ok=True)
            subset = "dev-clean" if smoke_test else "train-clean-100"
            torchaudio.datasets.LIBRISPEECH(root=dl_root, url=subset, download=True)
            self.records = _scan_librispeech_dir(dl_root, limit=scan_limit, smoke_test=smoke_test)
            self.layout_mode = f"openslr_{subset}"

        rng = random.Random(seed)
        rng.shuffle(self.records)
        self.records = self.records[:max_samples]
        if not self.records:
            raise RuntimeError(f"Zero LibriSpeech audio samples found in {data_dir}")

        self._tokenizer = None
        self._feature_extractor = None
        self._mel_transform = None

    def _ensure_whisper_tools(self) -> None:
        if self._tokenizer is not None:
            return
        try:
            from transformers import WhisperFeatureExtractor, WhisperTokenizer

            self._tokenizer = WhisperTokenizer.from_pretrained(
                "openai/whisper-tiny", language="en", task="transcribe"
            )
            self._feature_extractor = WhisperFeatureExtractor.from_pretrained(
                "openai/whisper-tiny"
            )
        except Exception:
            self._tokenizer = "char_fallback"
            self._feature_extractor = "torchaudio_fallback"

    def __len__(self) -> int:
        return len(self.records)

    def sample_key(self, idx: int) -> str:
        return str(self.records[idx]["id"])

    def reopen_handles(self) -> None:
        if self.records:
            _ = os.stat(self.records[0]["audio_path"])

    def stage_transcript_tokenize(self, idx: int) -> List[int]:
        """Short metadata stage: tokenize short transcript text."""
        self._ensure_whisper_tools()
        text = self.records[idx]["text"]
        if self._tokenizer == "char_fallback":
            ids = [min(31, max(1, ord(c) - 95)) for c in text[:96]]
            return ids if ids else [1]
        return list(self._tokenizer(text, truncation=True, max_length=64).input_ids)

    def stage_audio_decode_resample(self, idx: int):
        """Long I/O + audio decode + 16 kHz mono resampling stage."""
        import torch
        import torchaudio

        audio_path = self.records[idx]["audio_path"]
        try:
            wav, sr = torchaudio.load(audio_path)
        except Exception:
            import soundfile as sf

            data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
            wav = torch.from_numpy(data.T.copy())

        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)
        if wav.numel() > self.max_audio_samples:
            wav = wav[: self.max_audio_samples]
        return wav.to(torch.float16)

    def stage_mel_spectrogram_extract(self, idx: int, wav):
        """Long DSP stage: extract Whisper 80-bin Log-Mel spectrogram [80, 3000] (compact float16)."""
        import torch

        wav_f32 = wav.to(torch.float32)
        self._ensure_whisper_tools()
        if self._feature_extractor != "torchaudio_fallback":
            feats = self._feature_extractor(
                wav_f32.numpy(), sampling_rate=self.sample_rate, return_tensors="pt"
            )
            return feats.input_features.squeeze(0).to(torch.float16).contiguous()

        import torchaudio

        if self._mel_transform is None:
            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate, n_fft=400, hop_length=160, n_mels=80
            )
        mel = torch.log(torch.clamp(self._mel_transform(wav_f32), min=1e-5))
        return mel.to(torch.float16).contiguous()


class UCF101RealDataset:
    """UCF101 real video action recognition loader (generalization task)."""

    STAGE_META = [
        {"name": "label_index_lookup", "reusable": True, "is_model_compute": False, "required_by_model": True},
        {"name": "video_decode_frames", "reusable": True, "is_model_compute": False, "required_by_model": False},
        {"name": "clip_resize_normalize", "reusable": True, "is_model_compute": False, "required_by_model": True},
    ]

    def __init__(
        self,
        data_dir: str,
        max_samples: int = 2400,
        num_frames: int = 16,
        frame_size: int = 112,
        seed: int = 11,
    ) -> None:
        self.data_dir = data_dir
        self.num_frames = num_frames
        self.frame_size = frame_size

        search_root = _find_first_dir(data_dir, ("train", "Train")) or data_dir
        video_items: List[Tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames.sort()
            cls_name = os.path.basename(dirpath)
            for fn in sorted(filenames):
                if fn.lower().endswith((".avi", ".mp4", ".mkv")):
                    video_items.append((os.path.join(dirpath, fn), cls_name))

        # Fallback if train/ contained metadata rather than videos
        if not video_items:
            for dirpath, dirnames, filenames in os.walk(data_dir):
                dirnames.sort()
                cls_name = os.path.basename(dirpath)
                for fn in sorted(filenames):
                    if fn.lower().endswith((".avi", ".mp4", ".mkv")):
                        video_items.append((os.path.join(dirpath, fn), cls_name))

        # Handle flat mirrors where videos live in one folder using v_<ClassName>_gXX_cXX.avi
        raw_classes = {c for _, c in video_items}
        if len(raw_classes) <= 1 and video_items:
            parsed_items: List[Tuple[str, str]] = []
            for p, orig_c in video_items:
                bn = os.path.basename(p)
                parts = bn.split("_")
                if bn.startswith("v_") and len(parts) >= 3:
                    parsed_items.append((p, parts[1]))
                else:
                    parsed_items.append((p, orig_c))
            video_items = parsed_items
            self.layout_mode = "ucf101_filename_classes"
        else:
            self.layout_mode = "ucf101_split_folders"

        classes = sorted({c for _, c in video_items})
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.num_classes = max(2, len(classes))
        self.records = [
            {"id": os.path.basename(p), "path": p, "label": self.class_to_idx[c]}
            for p, c in video_items
        ]
        rng = random.Random(seed)
        rng.shuffle(self.records)
        self.records = self.records[:max_samples]
        if not self.records:
            raise RuntimeError(f"Zero UCF101 videos found in {data_dir}")

    def __len__(self) -> int:
        return len(self.records)

    def sample_key(self, idx: int) -> str:
        return str(self.records[idx]["id"])

    def reopen_handles(self) -> None:
        if self.records:
            _ = os.stat(self.records[0]["path"])

    def stage_label_index_lookup(self, idx: int) -> int:
        """Short metadata stage: return integer class index."""
        return int(self.records[idx]["label"])

    def stage_video_decode_frames(self, idx: int):
        """Long video decode stage: sample 16 frames evenly using OpenCV."""
        import cv2
        import numpy as np

        path = self.records[idx]["path"]
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        if total > 0:
            indices = np.linspace(0, max(0, total - 1), self.num_frames, dtype=int)
            for target_idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            seq_frames = []
            max_probe = self.num_frames * 2
            while len(seq_frames) < max_probe:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                seq_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if seq_frames:
                sel = np.linspace(0, len(seq_frames) - 1, min(self.num_frames, len(seq_frames)), dtype=int)
                frames = [seq_frames[int(i)] for i in sel]
        cap.release()
        while len(frames) < self.num_frames:
            if frames:
                frames.append(frames[-1])
            else:
                frames.append(np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8))
        return np.stack(frames[: self.num_frames], axis=0)  # [T, H, W, 3]

    def stage_clip_resize_normalize(self, idx: int, frames_np):
        """Preprocess stage: resize frames to 112x112 and normalize to [3, T, H, W]."""
        import cv2
        import numpy as np
        import torch

        resized = [
            cv2.resize(f, (self.frame_size, self.frame_size), interpolation=cv2.INTER_LINEAR)
            for f in frames_np
        ]
        arr = np.stack(resized, axis=0).astype(np.float32) / 255.0  # [T, H, W, 3]
        mean = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
        std = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)
        arr = (arr - mean) / std
        tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).to(torch.float16).contiguous()  # [3, T, H, W]
        return tensor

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


def auto_find_dataset_dir(task_id: str, explicit_dir: Optional[str] = None) -> str:
    """Locate dataset directory automatically under /kaggle/input or explicit path."""
    if explicit_dir and explicit_dir != "auto":
        if not os.path.exists(explicit_dir):
            raise FileNotFoundError(f"Explicit --data-dir not found: {explicit_dir}")
        return explicit_dir

    search_roots = ["/kaggle/input", os.path.expanduser("~/datasets"), "./data"]
    keywords = DATASET_KEYWORDS.get(task_id, (task_id,))

    for root in search_roots:
        if not os.path.isdir(root):
            continue
        entries = sorted(os.listdir(root))
        for entry in entries:
            full = os.path.join(root, entry)
            if os.path.isdir(full) and any(kw in entry.lower() for kw in keywords):
                return full
        # Fallback: scan one level deeper inside /kaggle/input
        for entry in entries:
            full = os.path.join(root, entry)
            if os.path.isdir(full):
                for sub in sorted(os.listdir(full)):
                    sub_full = os.path.join(full, sub)
                    if os.path.isdir(sub_full) and any(kw in sub.lower() for kw in keywords):
                        return sub_full

    if task_id == "audio_transcription":
        # LibriSpeech supports automatic fallback download via torchaudio
        return "/tmp/librispeech_dl"

    raise FileNotFoundError(
        f"Could not auto-detect dataset for '{task_id}' under {search_roots}. "
        f"Attach the dataset via Kaggle '+ Add Input' or pass --data-dir."
    )


def _find_first_file(root: str, target_names: Tuple[str, ...]) -> Optional[str]:
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn in target_names:
                return os.path.join(dirpath, fn)
    return None


def _find_first_dir(root: str, target_names: Tuple[str, ...]) -> Optional[str]:
    for dirpath, dirnames, _ in os.walk(root):
        for dn in dirnames:
            if dn in target_names:
                return os.path.join(dirpath, dn)
    return None


class COCODetectionRealDataset:
    """MS COCO 2017 real object detection loader with separable stages."""

    STAGE_META = [
        {"name": "annotation_parse", "reusable": True, "is_model_compute": False},
        {"name": "image_decode_resize", "reusable": True, "is_model_compute": False},
        {"name": "bbox_target_prep", "reusable": True, "is_model_compute": False},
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

        with open(ann_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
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
        """Long I/O + CPU stage: decode JPEG and resize RGB tensor."""
        import numpy as np
        import torch
        from PIL import Image

        path = self.records[idx]["path"]
        with Image.open(path) as im:
            im = im.convert("RGB").resize(
                (self.image_size, self.image_size), Image.BILINEAR
            )
            arr = np.asarray(im, dtype=np.float32) / 255.0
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


# 19 standard Cityscapes palette RGB colors (classes 0..18) for paired-image quantization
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


class CityscapesRealDataset:
    """Cityscapes real semantic segmentation loader (official or paired Kaggle format)."""

    STAGE_META = [
        {"name": "class_lut_lookup", "reusable": True, "is_model_compute": False},
        {"name": "image_decode_resize", "reusable": True, "is_model_compute": False},
        {"name": "mask_decode_quantize", "reusable": True, "is_model_compute": False},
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

        # Layout A: Official Cityscapes (leftImg8bit + gtFine)
        left_dir = _find_first_dir(data_dir, ("leftImg8bit",))
        gt_dir = _find_first_dir(data_dir, ("gtFine",))
        if left_dir and gt_dir:
            for split in ("train", "val"):
                split_left = os.path.join(left_dir, split)
                split_gt = os.path.join(gt_dir, split)
                if not os.path.isdir(split_left) or not os.path.isdir(split_gt):
                    continue
                for dirpath, _, filenames in os.walk(split_left):
                    rel = os.path.relpath(dirpath, split_left)
                    for fn in filenames:
                        if fn.endswith("_leftImg8bit.png"):
                            stem = fn[: -len("_leftImg8bit.png")]
                            mask_fn = f"{stem}_gtFine_labelIds.png"
                            mask_path = os.path.join(split_gt, rel, mask_fn)
                            if os.path.exists(mask_path):
                                self.records.append(
                                    {
                                        "id": stem,
                                        "mode": "official",
                                        "img_path": os.path.join(dirpath, fn),
                                        "mask_path": mask_path,
                                    }
                                )

        # Layout B: Kaggle side-by-side paired RGB+mask images (train/*.jpg or *.png)
        if not self.records:
            train_dir = _find_first_dir(data_dir, ("train",)) or data_dir
            for dirpath, _, filenames in os.walk(train_dir):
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
        """Long I/O + CPU stage: decode RGB photo and resize."""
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
            arr = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def stage_mask_decode_quantize(self, idx: int, meta: Dict[str, Any]):
        """Long CPU stage: decode pixel mask and map/quantize to 19 trainIds."""
        import numpy as np
        import torch
        from PIL import Image

        rec = self.records[idx]
        if rec["mode"] == "official":
            with Image.open(rec["mask_path"]) as m:
                m = m.resize((self.width, self.height), Image.NEAREST)
                raw = np.asarray(m, dtype=np.int64)
            out = np.full_like(raw, 255, dtype=np.int64)
            for k, v in self._id_to_trainid.items():
                out[raw == k] = v
            return torch.from_numpy(out)

        with Image.open(rec["mask_path"]) as im:
            im = im.convert("RGB")
            w, h = im.size
            mask_rgb = im.crop((w // 2, 0, w, h)).resize(
                (self.width, self.height), Image.NEAREST
            )
            arr = np.asarray(mask_rgb, dtype=np.int32)
        palette = np.array(_CITYSCAPES_PALETTE, dtype=np.int32)  # [19, 3]
        diff = arr[:, :, None, :] - palette[None, None, :, :]
        dist2 = np.sum(diff * diff, axis=-1)
        train_ids = np.argmin(dist2, axis=-1).astype(np.int64)
        return torch.from_numpy(train_ids)


class LibriSpeechRealDataset:
    """LibriSpeech real ASR dataset loader with explicit Mel-spectrogram stage."""

    STAGE_META = [
        {"name": "transcript_tokenize", "reusable": True, "is_model_compute": False},
        {"name": "audio_decode_resample", "reusable": True, "is_model_compute": False},
        {"name": "mel_spectrogram_extract", "reusable": True, "is_model_compute": False},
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
        self.records: List[Dict[str, str]] = []

        # Discover .trans.txt transcripts + .flac/.wav audio files
        transcripts: Dict[str, str] = {}
        audio_files: Dict[str, str] = {}
        if os.path.isdir(data_dir):
            for dirpath, _, filenames in os.walk(data_dir):
                for fn in filenames:
                    if fn.endswith(".trans.txt"):
                        with open(os.path.join(dirpath, fn), "r", encoding="utf-8") as tf:
                            for line in tf:
                                parts = line.strip().split(" ", 1)
                                if len(parts) == 2:
                                    transcripts[parts[0]] = parts[1].strip().lower()
                    elif fn.lower().endswith((".flac", ".wav")):
                        utt_id = os.path.splitext(fn)[0]
                        audio_files[utt_id] = os.path.join(dirpath, fn)

        for utt_id, apath in audio_files.items():
            if utt_id in transcripts:
                self.records.append(
                    {"id": utt_id, "audio_path": apath, "text": transcripts[utt_id]}
                )

        # Fallback: official OpenSLR download via torchaudio if local mirror has no .trans.txt
        if not self.records:
            import torchaudio

            dl_root = "/tmp/librispeech_dl"
            os.makedirs(dl_root, exist_ok=True)
            subset = "dev-clean" if smoke_test else "train-clean-100"
            ds = torchaudio.datasets.LIBRISPEECH(root=dl_root, url=subset, download=True)
            for i in range(min(len(ds), max_samples)):
                rel_path = ds._walker[i]
                full_flac = os.path.join(ds._path, rel_path + ds._ext_audio)
                fileid = os.path.basename(rel_path)
                speaker, chapter, _ = fileid.split("-")
                trans_file = os.path.join(
                    ds._path, speaker, chapter, f"{speaker}-{chapter}{ds._ext_txt}"
                )
                txt = ""
                if os.path.exists(trans_file):
                    with open(trans_file, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.startswith(fileid + " "):
                                txt = line.split(" ", 1)[1].strip().lower()
                                break
                if os.path.exists(full_flac) and txt:
                    self.records.append({"id": fileid, "audio_path": full_flac, "text": txt})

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

        wav, sr = torchaudio.load(self.records[idx]["audio_path"])
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.sample_rate)
        wav = wav.squeeze(0)
        if wav.numel() > self.max_audio_samples:
            wav = wav[: self.max_audio_samples]
        return wav.to(torch.float32)

    def stage_mel_spectrogram_extract(self, idx: int, wav):
        """Long DSP stage: extract Whisper 80-bin Log-Mel spectrogram [80, 3000]."""
        import torch

        self._ensure_whisper_tools()
        if self._feature_extractor != "torchaudio_fallback":
            feats = self._feature_extractor(
                wav.numpy(), sampling_rate=self.sample_rate, return_tensors="pt"
            )
            return feats.input_features.squeeze(0).contiguous()

        import torchaudio

        if self._mel_transform is None:
            self._mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate, n_fft=400, hop_length=160, n_mels=80
            )
        mel = torch.log(torch.clamp(self._mel_transform(wav), min=1e-5))
        return mel.contiguous()


class UCF101RealDataset:
    """UCF101 real video action recognition loader (generalization task)."""

    STAGE_META = [
        {"name": "label_index_lookup", "reusable": True, "is_model_compute": False},
        {"name": "video_decode_frames", "reusable": True, "is_model_compute": False},
        {"name": "clip_resize_normalize", "reusable": True, "is_model_compute": False},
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
        for dirpath, _, filenames in os.walk(search_root):
            cls_name = os.path.basename(dirpath)
            for fn in sorted(filenames):
                if fn.lower().endswith((".avi", ".mp4", ".mkv")):
                    video_items.append((os.path.join(dirpath, fn), cls_name))

        # Fallback if train/ contained metadata rather than videos
        if not video_items:
            for dirpath, _, filenames in os.walk(data_dir):
                cls_name = os.path.basename(dirpath)
                for fn in sorted(filenames):
                    if fn.lower().endswith((".avi", ".mp4", ".mkv")):
                        video_items.append((os.path.join(dirpath, fn), cls_name))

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
        tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).contiguous()  # [3, T, H, W]
        return tensor

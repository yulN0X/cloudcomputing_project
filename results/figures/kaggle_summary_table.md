# Kaggle Real-Data Benchmark Summary (Tesla T4, 3 Seeds x 6 Policies = 72 Runs)

| Task | Model | Budget (MB) | `epoch_no_cache` (s) | `static_young` (s) | `naive_cache_all` (s / Evict) | **`dynamic_stage_aware` (s / Cached / Evict)** | Speedup vs Epoch / Naive |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **COCO** | Faster R-CNN ResNet50-FPN v2 | 420 | 397.49 ± 115.73 | 315.26 ± 17.98 | 310.03 ± 19.46 (0) | **309.42 ± 21.92** (`image_decode_resize`, 0) | **-22.2%** / **-0.2%** |
| **Cityscapes** | DeepLabV3 ResNet50 | 280 | 1142.57 ± 383.28 | 781.86 ± 54.59 | 700.22 ± 10.42 (4,289) | **400.41 ± 27.89** (`mask_decode_quantize`, 0) | **-65.0%** / **-42.8%** |
| **LibriSpeech** | Whisper-Tiny | 650 | 228.88 ± 71.21 | 194.30 ± 8.52 | 188.42 ± 10.22 (9,069) | **140.30 ± 14.19** (`mel_spectrogram_extract`, 0) | **-38.7%** / **-25.5%** |
| **UCF101** | 3D ResNet-18 | 700 | 325.80 ± 21.41 | 321.21 ± 22.68 | 330.03 ± 24.25 (5,384) | **308.94 ± 13.83** (`none (anti-thrash)`, 0) | **-5.2%** / **-6.4%** |

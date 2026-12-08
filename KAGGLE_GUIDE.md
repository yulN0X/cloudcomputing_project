# Panduan Lengkap: Upload ke GitHub & Jalankan Eksperimen Data Asli di Kaggle GPU

Panduan ini menjelaskan langkah demi langkah untuk mendorong kode `project_revisi/` ke GitHub kelompok Anda, menjalankan eksperimen **data asli berskala besar + model *pretrained* + checkpointing `.pt` & fault injection nyata** di **Kaggle GPU (T4 x2)**, lalu menarik hasilnya kembali untuk menyusun pembaruan paper.

---

## 1. Apa yang Di-upload ke GitHub (dan Apa yang Diblokir)

File [.gitignore](file:///Users/njul/Coolyah/sem7/tcc/wdosen/project_revisi/.gitignore) sudah disiapkan otomatis sehingga **hanya file kode, konfigurasi, notebook, paper, dan ringkasan hasil** yang masuk ke GitHub:
- **Masuk GitHub:** `README.md`, `LICENSE`, `requirements.txt`, `.gitignore`, `KAGGLE_GUIDE.md`, `PENJELASAN_TAHAPAN.md`, `configs/`, `src/`, `notebooks/`, `results/*.csv` & `*.json`, `paper/main.tex`, `paper/references.bib`, `paper/main.pdf`.
- **Otomatis Diblokir `.gitignore`:** file bobot/checkpoint (`.pt`, `.pth`, `.ckpt`), dataset mentah, cache sementara (`stage_cache/`, `tmp_ckpts/`), `__pycache__/`, `.DS_Store`, file `*.cleaned.*`, dan file intermediate LaTeX.

### Perintah Push ke GitHub (Dari Laptop Anda)
Buat dulu repositori kosong (disarankan **Public** agar Kaggle mudah `git clone` tanpa token) di GitHub, misalnya `https://github.com/<USERNAME>/<REPO>.git`, lalu jalankan:

```bash
cd /Users/njul/Coolyah/sem7/tcc/wdosen/project_revisi
git init
git status                # pastikan tidak ada file .pt / dataset / .cleaned.* yang ikut
git add .
git commit -m "Add 3-layer selective caching, dynamic checkpointing, and Kaggle real-data notebooks"
git branch -M main
git remote add origin https://github.com/<USERNAME>/<REPO>.git
git push -u origin main
```

> **Catatan Rubrik Teamwork:** Pastikan keempat anggota kelompok (`Fauzul`, `Rahardian`, `Rafi`, `Arya`) masing-masing melakukan *commit* pada repositori ini sebelum deadline Week 16.

---

## 2. Pembagian 4 Task di Kaggle (4 Akun Anggota = 120 Jam GPU/Minggu)

Setiap akun Kaggle gratis mendapat **~30 jam GPU/minggu** (T4 x2). Karena kelompok terdiri dari 4 mahasiswa, jalankan **1 notebook per anggota secara paralel**:

| Anggota | Notebook yang Di-import | Dataset Kaggle (`+ Add Input`) | Model Pretrained Resmi |
| :--- | :--- | :--- | :--- |
| **Anggota 1** | `notebooks/01_kaggle_detection_coco.ipynb` | `awsaf49/coco-2017-dataset` | `Faster R-CNN ResNet50-FPN v2` |
| **Anggota 2** | `notebooks/02_kaggle_segmentation_cityscapes.ipynb` | `bulentsiyah/cityscapes-data` *(atau `dansbecker/cityscapes-image-to-image`)* | `DeepLabV3 ResNet50` |
| **Anggota 3** | `notebooks/03_kaggle_asr_librispeech.ipynb` | `rtatman/librispeech-asr-corpus` *(atau auto-download OpenSLR)* | `Whisper-Tiny` |
| **Anggota 4** | `notebooks/04_kaggle_video_ucf101.ipynb` | `matthewjansen/ucf101-action-recognition` | `3D ResNet-18 (Kinetics-400)` |

---

## 3. Langkah Menjalankan di Kaggle Notebooks

1. **Import Notebook:** Buka Kaggle $\rightarrow$ **Code** $\rightarrow$ **New Notebook** $\rightarrow$ **File $\rightarrow$ Import Notebook**, lalu pilih salah satu file `.ipynb` dari folder `notebooks/`.
2. **Aktifkan GPU & Internet (Panel Kanan Kaggle):**
   - **Accelerator:** pilih **`GPU T4 x2`** (pastikan akun Kaggle sudah verifikasi nomor HP agar GPU & Internet aktif).
   - **Internet:** ubah ke **`ON`** (wajib untuk `git clone` GitHub dan mengunduh bobot *pretrained* resmi `torchvision`/`transformers`).
3. **Tambahkan Dataset (Tanpa Download ke Laptop!):**
   - Klik **"+ Add Input"** $\rightarrow$ cari slug dataset di tabel atas $\rightarrow$ klik **Add**.
   - Dataset langsung ter-mount instan di `/kaggle/input/...`.
4. **Update URL Repo di Cell 2:**
   - Ganti baris `REPO_URL = 'https://github.com/USERNAME/REPO.git'` dengan URL repo GitHub kelompok Anda.
5. **Jalankan Smoke Test (~2 Menit) Dulu:**
   - Jalankan **Cell 1 $\rightarrow$ Cell 2 $\rightarrow$ Cell 3**.
   - Cell 3 menjalankan `--smoke-test` (`64` sampel, `2` epoch, `1` seed, `MTBF=20s`) untuk memverifikasi pembacaan dataset asli, bobot *pretrained*, caching LRU berbudget ketat (`120 MB`), penyimpanan `.pt` nyata, dan pemulihan saat injeksi kegagalan.
6. **Jalankan Full Benchmark (3 Seeds + Ablasi) di Background:**
   - Pada **Cell 4**, ubah `RUN_FULL = False` menjadi **`RUN_FULL = True`**.
   - Klik tombol kanan atas **Save Version $\rightarrow$ Save & Run All (Commit)**.
   - Proses akan berjalan di server Kaggle hingga selesai (maks. 12 jam/sesi) walaupun laptop Anda dimatikan.
7. **Unduh Hasil ke Laptop & Update Paper:**
   - Setelah versi notebook berstatus *Succeeded*, buka tab **Output** $\rightarrow$ folder `results/` $\rightarrow$ unduh:
     - `results_<task>.csv`
     - `summary_<task>.json`
     - `stage_decisions_<task>.json`
     - `loss_curve_<task>.csv`
   - Simpan file-file hasil tersebut ke folder `results/kaggle_real/` di repositori lokal Anda, lalu kabari saya agar angka pengukuran Kaggle nyata kita masukkan ke `paper/main.tex`!

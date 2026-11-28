# M6.1 — Research Artifact Audit

Dokumen ini mencatat hasil audit terhadap seluruh artefak penelitian **WildlifeRescueVision** pada repositori lokal (`D:\PROJECT SEMESTER 5\WildlifeRescueVision`) serta artefak eksperimen yang tersimpan di Google Drive.

---

## 1. Inventaris Artefak yang Ditemukan

### A. Artefak Lokal (Terverifikasi di Workspace)

| Kategori | Path | Status | Validitas |
|---|---|---|---|
| **Konfigurasi Utama** | `config.py` | Tersedia | Valid — parameter model, inference (`imgsz=640`, `conf=0.25`, `device="cpu"`), dan default enhancement M3 (`NOISE_THRESHOLD=2.0`, `CLAHE_CLIP_LIMIT=2.0`, `GAMMA_VALUE=1.0`). |
| **Pipeline Deteksi (M2)** | `src/detection.py`, `src/preprocessing.py` | Tersedia | Valid — 14 unit tests lulus (`tests/`). |
| **Pipeline Enhancement (M3)** | `src/enhancement.py` | Tersedia | Valid — LAB luminance (`L`-channel only), bilateral kondisional + CLAHE + gamma opsional. |
| **Aplikasi UI (M4.5)** | `app.py` | Tersedia | Valid — mendukung dual-model (`models/best.pt` dan `models/yolo11n.pt`). |
| **Model Checkpoints** | `models/best.pt`, `models/yolo11n.pt` | Tersedia | Valid — `best.pt` (5,53 MB, 44 kelas); `yolo11n.pt` (5,61 MB, 80 kelas COCO). |
| **Dataset Processed (M4.2)** | `datasets/processed/` (`data.yaml`, `dataset_manifest.csv`) | Tersedia | Valid — 7.616 gambar unik (5.331 train, 1.143 valid, 1.142 test), 44 kelas, 0% leakage SHA-256. |
| **Audit Dataset (M4.1)** | `outputs/dataset_audit/` | Tersedia | Valid — `dataset_audit.json`, `class_statistics.csv`, `split_statistics.csv`, `duplicate_groups.json`. |
| **Notebook Training (M4.3)** | `notebooks/m43_colab_training.ipynb` | Tersedia | Valid — konfigurasi training Colab GPU (`epochs=50`, `batch=16`, `imgsz=640`, `patience=12`). |
| **Script Evaluasi (M5.2)** | `scripts/evaluate_m52.py` | Tersedia | Valid — terverifikasi melalui `--smoke-test` (3 gambar CPU). |
| **Smoke Test M5.2 (Lokal)** | `outputs/m52/smoke_test/` | Tersedia | Pendukung teknis saja — hanya 3 gambar, **bukan** hasil penelitian final. |
| **Dokumentasi M1–M5.2** | `docs/M1_Report.md` s.d. `docs/M5_2_Colab_Evaluation_Report` / Guide | Tersedia | Valid sebagai dokumentasi proses SDLC. |

### B. Artefak Eksternal (Google Drive — Belum Tersinkron ke Lokal)

| Kategori | Lokasi Google Drive | File Utama | Status Penggunaan |
|---|---|---|---|
| **Training Logs (M4.3)** | `WildlifeRescueVision/runs/yolo11n_m43_wildlife/` | `results.csv`, `results.png`, `weights/last.pt` | Ringkasan angka tersedia dari laporan eksperimen (Best epoch 47). |
| **Full Test Eval (M5.2)** | `WildlifeRescueVision/M5_2_Full_Evaluation` | `comparison_summary.json`, `comparison_metrics.csv`, `evaluation_report.md` | **Data hasil penelitian utama** (angka ringkasan tersedia, file mentah di Drive). |
| **Per-Class Analysis (M5.3)** | `WildlifeRescueVision/M5_3_Per_Class_Analysis` | CSV per-class mAP50 & delta | **Data hasil penelitian utama** (file CSV mentah berada di Drive, belum ada di lokal). |
| **Visual Analysis (M5.4)** | `WildlifeRescueVision/M5_4_Visual_Analysis` | 12 sampel visual & ringkasan confidence | **Data pendukung kualitatif** (berada di Drive). |

---

## 2. Klasifikasi Data untuk Penulisan Akademik

1. **Data Utama Hasil Penelitian (Primary Quantitative Evidence)**:
   - Statistik dataset M4.2 (`7.616` gambar unik, `44` kelas, split `5.331 / 1.143 / 1.142`).
   - Hasil Full Test Evaluation **M5.2** pada 1.142 gambar test (Original vs Enhanced: Precision, Recall, mAP50, mAP50-95, Inference Time, dan Delta).
   - Hasil Per-Class Analysis **M5.3** dari CSV aktual di Google Drive (`M5_3_Per_Class_Analysis`).
2. **Data Pendukung & Konteks (Supporting Evidence)**:
   - Ringkasan training/validation **M4.3** (Epoch 50, Best epoch 47, val mAP50 `0.8752`) — digunakan hanya untuk konteks proses training, **tidak** dicampur dengan metrik evaluasi test M5.2.
   - Hasil Visual Analysis **M5.4** (12 sampel) — digunakan hanya sebagai ilustrasi kualitatif perubahan *confidence score*.
   - Smoke test lokal (`outputs/m52/smoke_test/`, `outputs/detection/`) — bukti verifikasi pipeline perangkat lunak, bukan metrik penelitian.

---

## 3. Artefak yang Hilang di Lokal & Keterbatasan Reproduksi

1. **Sinkronisasi File Google Drive ke Lokal**:
   - File mentah `M5_2_Full_Evaluation`, `M5_3_Per_Class_Analysis`, `M5_4_Visual_Analysis`, dan log epoch `results.csv` (M4.3) belum disalin ke folder `outputs/` lokal. Angka detail per kelas pada M5.3 tidak dapat dikutip satu per satu sebelum file CSV dari Drive disinkronkan.
2. **Keterbatasan Reproduksi M5.4**:
   - Rekonstruksi pipeline enhancement pada runtime **M5.4** belum terverifikasi identik 100% dengan implementasi `src/enhancement.py` yang digunakan pada **M5.2**. Oleh karena itu, temuan M5.4 dibatasi sebagai observasi kualitatif.
3. **Perbedaan Kecil Hitungan Instance Test**:
   - Audit lokal M4.3 mencatat 1.306 bounding box pada `datasets/processed/test/labels/`, sedangkan laporan run M5.2 Colab mencatat 1.307 instances. Perbedaan 1 instance ini perlu dicatat saat menyinkronkan log `comparison_summary.json` dari Drive.

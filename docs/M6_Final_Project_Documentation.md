# M6.5 — Final Project Documentation: WildlifeRescueVision

## 1. Project Overview
**WildlifeRescueVision** adalah sistem deteksi satwa liar Indonesia berbasis **YOLO11n**, **OpenCV**, **NumPy**, dan **Streamlit**, yang dikembangkan sebagai proyek penelitian *computer vision* untuk mengevaluasi pengaruh *image enhancement* terhadap performa deteksi satwa pada citra dengan potensi gangguan visual (kabut, asap, dan pencahayaan rendah).

---

## 2. SDLC Workflow & Milestones Status (M1–M6)

| Milestone | Ruang Lingkup | Status | Artefak Utama |
|---|---|---|---|
| **M1 — Foundation & Setup** | Setup Python 3.13.14, PyTorch CPU-only, Ultralytics, smoke test YOLO11n | ✅ Selesai | `config.py`, `scripts/run_yolo_test.py`, `docs/M1_Report.md` |
| **M2 — Core Pipeline & UI** | Validasi gambar, resize, pipeline deteksi `src/detection.py`, UI Streamlit awal | ✅ Selesai | `src/preprocessing.py`, `src/detection.py`, `app.py`, `tests/` (14 unit tests) |
| **M3 — Image Enhancement** | Pipeline LAB luminance (Bilateral Filter kondisional + CLAHE + Gamma opsional) | ✅ Selesai | `src/enhancement.py`, `scripts/run_m3_test.py`, `docs/M3_Report.md` |
| **M4.1 — Dataset Audit** | Audit read-only 3 dataset raw (8.761 gambar, 46 kelas, 605 grup duplikat SHA-256) | ✅ Selesai | `scripts/audit_datasets.py`, `outputs/dataset_audit/`, `docs/M4_Dataset_Audit.md` |
| **M4.2 — Dataset Preparation** | Deduplikasi SHA-256, normalisasi 44 kelas, split 70:15:15 (7.616 gambar unik) | ✅ Selesai | `scripts/prepare_dataset_m42.py`, `scripts/validate_dataset_m42.py`, `datasets/processed/` |
| **M4.3 — Model Training** | Fine-tuning YOLO11n 50 epoch di Colab GPU (best epoch 47, val mAP50 `0.8752`) | ✅ Selesai | `notebooks/m43_colab_training.ipynb`, `models/best.pt`, `docs/M4_3_Model_Training_Guide.md` |
| **M4.4 — Independent Eval** | Evaluasi awal model `best.pt` pada test split independen | ✅ Selesai | Hasil dicatat pada artefak evaluasi Colab |
| **M4.5 — Model Integration** | Integrasi `models/best.pt` (44 kelas) & selector dual-model di Streamlit | ✅ Selesai | `config.py`, `app.py` |
| **M5.1 — Eval Preparation** | Audit kesiapan evaluasi komparatif Original vs Enhanced pada 1.142 gambar test | ✅ Selesai | Laporan audit M5.1 |
| **M5.2 — Comparative Eval** | Script & eksekusi evaluasi penuh Original vs Enhanced (`1.142` gambar test) | ✅ Selesai | `scripts/evaluate_m52.py`, `docs/M5_2_Colab_Evaluation_Guide.md`, Drive `M5_2_Full_Evaluation` |
| **M5.3 — Per-Class Analysis** | Analisis perubahan mAP@50 per kelas pada test set | ✅ Selesai | Drive `WildlifeRescueVision/M5_3_Per_Class_Analysis` |
| **M5.4 — Visual Analysis** | Analisis kualitatif 12 sampel deteksi Original vs Enhanced | ✅ Selesai | Drive `WildlifeRescueVision/M5_4_Visual_Analysis` |
| **M6 — Final Documentation** | Audit artefak, konsolidasi hasil, metodologi, pembahasan, kesimpulan, README | ✅ Selesai | `docs/M6_*.md`, `docs/M6_Research_Results.csv`, `README.md` |

---

## 3. Ringkasan Hasil Penelitian Utama
- **Dataset**: 7.616 gambar unik (44 kelas satwa liar Indonesia), terbagi menjadi `5.331` train, `1.143` valid, dan `1.142` test.
- **Performa Full Test (M5.2)**:
  - **Original**: Precision `0.803744`, Recall `0.807582`, mAP@50 `0.791872`, mAP@50-95 `0.634142`, Inference `3.5806 ms`.
  - **Enhanced**: Precision `0.734965`, Recall `0.747564`, mAP@50 `0.730089`, mAP@50-95 `0.572641`, Inference `3.5249 ms`.
- **Kesimpulan**: Pipeline enhancement default M3 menurunkan seluruh metrik akurasi utama pada test dataset secara keseluruhan (`mAP@50` `−0.061783`), sehingga tidak direkomendasikan diterapkan secara seragam tanpa kalibrasi kondisi citra atau pelatihan ulang pada domain *enhanced*.

---

## 4. Lokasi Artefak Penting
- **Kode Aplikasi & Pipeline**: `app.py`, `config.py`, `src/preprocessing.py`, `src/enhancement.py`, `src/detection.py`.
- **Model Checkpoints**: `models/best.pt` (wildlife 44 kelas) dan `models/yolo11n.pt` (baseline COCO).
- **Dataset Terproses**: `datasets/processed/` (`data.yaml`, `dataset_manifest.csv`).
- **Artefak Hasil Eksperimen Colab (Google Drive)**:
  - `WildlifeRescueVision/M5_2_Full_Evaluation` (`comparison_summary.json`, `comparison_metrics.csv`, `evaluation_report.md`)
  - `WildlifeRescueVision/M5_3_Per_Class_Analysis`
  - `WildlifeRescueVision/M5_4_Visual_Analysis`
- **Dokumentasi Final M6**: `docs/M6_Research_Artifact_Audit.md`, `docs/M6_Research_Results.md`, `docs/M6_Research_Results.csv`, `docs/M6_Methodology_and_Reproducibility.md`, `docs/M6_Discussion_and_Conclusion.md`.

---

## 5. Status Proyek
Seluruh fase SDLC (**M1–M6**) telah selesai. Repositori siap digunakan untuk demo aplikasi Streamlit (`streamlit run app.py`) dan penyusunan laporan akademik/jurnal ilmiah (dengan catatan menyinkronkan CSV detail M5.3 dari Google Drive apabila tabel per-kelas lengkap dibutuhkan di naskah).

# M5.2 — Full Comparative Evaluation Report (Original vs Enhanced)

Dokumen ini mendokumentasikan hasil evaluasi komparatif penuh (**Original vs Enhanced**) pada **1.142 gambar test** menggunakan artefak resmi Google Colab yang telah disinkronkan ke `outputs/evaluation/M5/M5_2_Full_Evaluation/`.

---

## 1. Konfigurasi Eksperimen (Aktual)

Sumber: `outputs/evaluation/M5/M5_2_Full_Evaluation/comparison_summary.json`

| Parameter | Nilai |
|---|---|
| **Script Eksekusi** | `scripts/evaluate_m52.py` |
| **Model Checkpoint** | `models/best.pt` (44 kelas) |
| **Device** | `0` (Google Colab GPU) |
| **Image Size (`imgsz`)** | `640` |
| **Confidence Threshold (`conf`)** | `0.25` |
| **Batch Size** | `16` |
| **Jumlah Gambar Test** | `1.142` |

---

## 2. Statistik Batch Image Enhancement (M3 Default)

| Statistik Enhancement | Nilai |
|---|---|
| Total gambar diproses | `1.142` |
| Waktu total enhancement | `119,503 s` (`104,643 ms/gambar`) |
| Rata-rata estimasi noise | `8,115` |
| Bilateral Filter aktif | `1.133 / 1.142` gambar |
| CLAHE aktif | `1.142 / 1.142` gambar |
| Gamma Correction aktif | `0 / 1.142` gambar |

---

## 3. Hasil Perbandingan Metrik (Original vs Enhanced)

Sumber: `outputs/evaluation/M5/M5_2_Full_Evaluation/comparison_summary.json` dan `comparison_metrics.csv`.

| Metrik | Original | Enhanced | Delta (Enhanced − Original) |
|---|---:|---:|---:|
| **Precision** | 0.803744 | 0.734965 | −0.068779 |
| **Recall** | 0.807582 | 0.747564 | −0.060018 |
| **mAP@50** | 0.791872 | 0.730089 | −0.061783 |
| **mAP@50-95** | 0.634142 | 0.572641 | −0.061501 |
| **Preprocess Speed (ms/img)** | 1.0488 | 1.0050 | −0.0438 |
| **Inference Speed (ms/img)** | 3.5806 | 3.5249 | −0.0557 |
| **Postprocess Speed (ms/img)** | 2.3417 | 2.0769 | −0.2648 |

---

## 4. Artefak Pendukung M5.2
- `outputs/evaluation/M5/M5_2_Full_Evaluation/comparison_summary.json`
- `outputs/evaluation/M5/M5_2_Full_Evaluation/comparison_metrics.csv`
- `outputs/evaluation/M5/M5_2_Full_Evaluation/evaluation_report.md`
- Kurva & matriks validasi (`val_runs/original/` dan `val_runs/enhanced/`): `BoxF1_curve.png`, `BoxPR_curve.png`, `BoxP_curve.png`, `BoxR_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`.

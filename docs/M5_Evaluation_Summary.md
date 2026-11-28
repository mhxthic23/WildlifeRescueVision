# M5 — Evaluation Summary (M5.1 – M5.4)

Dokumen ini merangkum seluruh hasil **Milestone 5 (Testing & Comparative Evaluation)** pada proyek **WildlifeRescueVision** setelah sinkronisasi artefak Google Colab ke direktori lokal `outputs/evaluation/M5/`.

---

## 1. Ringkasan Eksekusi & Artefak M5

| Sub-Milestone | Deskripsi | Lokasi Artefak Lokal | Source Code Lokal |
|---|---|---|---|
| **M5.1** | Audit kesiapan evaluasi komparatif | Laporan audit M5.1 | — |
| **M5.2** | Evaluasi penuh Original vs Enhanced (1.142 gambar test, `best.pt`) | `outputs/evaluation/M5/M5_2_Full_Evaluation/` | ✅ `scripts/evaluate_m52.py` |
| **M5.3** | Analisis performa per kelas (44 kelas, 1.307 GT instances) | `outputs/evaluation/M5/M5_3_Per_Class_Analysis/` | ⚠️ Notebook Colab tidak tersedia |
| **M5.4** | Analisis visual kualitatif (12 sampel) | `outputs/evaluation/M5/M5_4_Visual_Analysis/` | ⚠️ Notebook Colab tidak tersedia |

---

## 2. Ringkasan Hasil Kuantitatif Utama (M5.2)

- **Original**: Precision `0.803744`, Recall `0.807582`, mAP@50 `0.791872`, mAP@50-95 `0.634142`, Inference `3.5806 ms/img`.
- **Enhanced (M3 Default)**: Precision `0.734965`, Recall `0.747564`, mAP@50 `0.730089`, mAP@50-95 `0.572641`, Inference `3.5249 ms/img`.
- **Delta (Enhanced − Original)**: Precision `−0.068779`, Recall `−0.060018`, mAP@50 `−0.061783`, mAP@50-95 `−0.061501`.

Detail lengkap tersedia di [M5_2_Full_Evaluation_Report.md](M5_2_Full_Evaluation_Report.md).

---

## 3. Ringkasan Analisis Per Kelas (M5.3) & Visual (M5.4)

- **M5.3**: Dari 44 kelas, 38 kelas aktif pada test set (`6` meningkat mAP@50, `11` tetap, `21` menurun) dan `6` kelas tidak memiliki sampel uji (`NaN`). Detail lengkap di [M5_3_Per_Class_Analysis_Report.md](M5_3_Per_Class_Analysis_Report.md).
- **M5.4**: Dari 12 sampel visual, jumlah deteksi sama pada semua sampel (`7` naik confidence, `5` turun confidence). Digunakan hanya sebagai ilustrasi kualitatif karena keterbatasan verifikasi rekonstruksi enhancement. Detail lengkap di [M5_4_Visual_Analysis_Report.md](M5_4_Visual_Analysis_Report.md).

---

## 4. Evaluasi Ketersediaan Source Code

- **M5.2 (`scripts/evaluate_m52.py`)**: Sudah tersedia di repositori lokal dan dipertahankan tanpa modifikasi.
- **M5.3 & M5.4**: Source notebook/script Colab tidak tersedia di `M5_Project_Sync/`. Sesuai kaidah integritas penelitian, script lokal tidak dibuat ulang secara spekulatif agar tidak mengklaim kesetaraan implementasi yang tidak terverifikasi.

---

## 5. Status M5
**Milestone M5 selesai dan terintegrasi penuh di repositori lokal.** Seluruh artefak hasil penelitian, tabel perbandingan, dan laporan evaluasi M5.2–M5.4 kini tersedia di `outputs/evaluation/M5/` dan `docs/`.

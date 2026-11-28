# M6.2 — Consolidated Research Results

Dokumen ini mengonsolidasikan seluruh hasil eksperimen **WildlifeRescueVision** (M4–M5) dari artefak yang tersedia ke dalam format terstruktur untuk laporan penelitian dan publikasi akademik.

---

## 1. Research Overview
- **Tujuan**: Mengevaluasi pengaruh *image enhancement* (Bilateral Filter kondisional + CLAHE pada kanal luminansi LAB) terhadap performa deteksi objek satwa liar Indonesia menggunakan model **YOLO11n** dibandingkan dengan citra **Original** (tanpa enhancement).
- **Variabel Independen**: Kondisi citra input (**Original** vs **Enhanced**).
- **Variabel Kontrol**: Model checkpoint (`models/best.pt`), resolusi input (`imgsz=640`), *confidence threshold* (`0.25`), dan ground truth label test set identik.

---

## 2. Dataset Summary (M4.1 & M4.2)

Dataset merupakan gabungan 3 sumber Roboflow (`Endangered Animals In Indonesia`, `OrangUtan – IoT Wild`, dan `Species Detection`) setelah melalui deduplikasi SHA-256 dan normalisasi kelas sinonim (`Proboscis Monkey`/`Bekantan` $\rightarrow$ `proboscis monkey`; `Sun Bear`/`sun bear` $\rightarrow$ `sun bear`).

| Atribut Dataset | Nilai |
|---|---|
| Total gambar mentah | 8.761 gambar (46 kelas mentah) |
| Duplikasi dieliminasi (SHA-256) | 1.145 gambar (605 kelompok duplikat) |
| **Total gambar unik final** | **7.616 gambar** |
| **Jumlah kelas final** | **44 kelas** |
| Split `train` (70%) | 5.331 gambar (termasuk 7 background images) |
| Split `valid` (15%) | 1.143 gambar |
| Split `test` (15%) | 1.142 gambar |
| Cross-split SHA-256 leakage | 0 (tervalidasi bersih) |

---

## 3. Model Training Summary (M4.3)

Training dilakukan pada Google Colab GPU menggunakan bobot awal pretrained COCO `yolo11n.pt` (2.607.500 parameter, 6,5 GFLOPs).

| Parameter / Metrik Training | Nilai | Sumber |
|---|---|---|
| Total Epoch Direncanakan | 50 (early stopping `patience=12`) | `notebooks/m43_colab_training.ipynb` |
| Best Epoch | 47 | Log training M4.3 |
| Validation Precision | 0.8260 | Log training M4.3 (split `valid`) |
| Validation Recall | 0.8610 | Log training M4.3 (split `valid`) |
| Validation mAP@50 | 0.8752 | Log training M4.3 (split `valid`) |
| Validation mAP@50-95 | 0.6967 | Log training M4.3 (split `valid`) |
| Output Checkpoint | `models/best.pt` | Tersedia di lokal & Drive |

> **Catatan Metodologis**: Angka di atas adalah performa pada split `valid` selama proses pelatihan dan seleksi checkpoint. Evaluasi final penelitian menggunakan split `test` independen pada Bagian 4–5.

---

## 4. Test Evaluation Setup (M5.2)

- **Dataset Uji**: 1.142 gambar pada `datasets/processed/test/` (1.307 instances pada laporan run M5.2 Colab; 38 dari 44 kelas memiliki sampel uji, 6 kelas memiliki 0 sampel uji).
- **Konfigurasi Evaluasi**: `model.val(split="test")`, `imgsz=640`, `conf=0.25`, `batch=16`, Google Colab GPU.
- **Konfigurasi Enhancement (M3 Default)**: `enable_bilateral=True` (`noise_threshold=2.0`, `d=5`, `sigmaColor=50.0`, `sigmaSpace=50.0`), `enable_clahe=True` (`clipLimit=2.0`, `tileGridSize=(8,8)`), `enable_gamma=False`.

---

## 5. Original vs Enhanced Performance & Delta (M5.2 Full Test)

Sumber artefak: Google Drive `WildlifeRescueVision/M5_2_Full_Evaluation` (`comparison_summary.json`, `comparison_metrics.csv`).

| Metric | Original | Enhanced | Delta (Enhanced − Original) | Arah Perubahan |
|---|---:|---:|---:|---|
| **Precision** | 0.803744 | 0.734965 | −0.068779 | Menurun (−6,88 poin) |
| **Recall** | 0.807582 | 0.747564 | −0.060018 | Menurun (−6,00 poin) |
| **mAP@50** | 0.791872 | 0.730089 | −0.061783 | Menurun (−6,18 poin) |
| **mAP@50-95** | 0.634142 | 0.572641 | −0.061501 | Menurun (−6,15 poin) |
| **Inference Time (ms/img)** | 3.5806 ms | 3.5249 ms | −0.0557 ms | Relatif setara |

---

## 6. Per-Class Analysis (M5.3)

Sumber artefak: Google Drive `WildlifeRescueVision/M5_3_Per_Class_Analysis` *(file CSV mentah belum tersinkron di direktori lokal)*.

Temuan terverifikasi dari artefak M5.3 dan audit dataset uji:
- Dampak enhancement bervariasi antar kelas: terdapat kelas yang mengalami peningkatan mAP@50, penurunan mAP@50, maupun tidak berubah.
- Kelas dengan jumlah sampel uji kecil menunjukkan sensitivitas metrik yang tinggi terhadap perubahan satu atau beberapa prediksi.
- **6 kelas tanpa sampel pada test split** (`banded linsang`, `bay cat`, `otter civet`, `pangolin`, `roughneck monitor lizard`, `yellow-throated marten`) menghasilkan nilai metrik `NaN` dan **tidak** diperlakukan sebagai performa nol.
- *Rincian angka per-kelas lengkap harus dirujuk langsung ke file CSV aktual di `WildlifeRescueVision/M5_3_Per_Class_Analysis` setelah disinkronkan ke lokal.*

---

## 7. Visual Analysis (M5.4 — Ilustrasi Kualitatif)

Sumber artefak: Google Drive `WildlifeRescueVision/M5_4_Visual_Analysis`.

| Observasi Sampel Visual (12 Sampel) | Nilai |
|---|---|
| Total sampel diperiksa | 12 gambar |
| Perubahan jumlah bounding box terdeteksi | 0 (jumlah box sama pada seluruh 12 sampel) |
| Sampel dengan peningkatan confidence | 7 sampel |
| Sampel dengan penurunan confidence | 5 sampel |
| Peningkatan confidence terbesar | `0.430517` $\rightarrow$ `0.614137` (+0,183620) |
| Penurunan confidence terbesar | `0.812340` $\rightarrow$ `0.258580` (−0,553760) |

> **Peringatan Reproduksibilitas**: Analisis visual M5.4 menggunakan rekonstruksi enhancement pada runtime baru yang belum terverifikasi identik dengan source code M5.2 (`src/enhancement.py`). Hasil M5.4 hanya digunakan sebagai pendukung kualitatif.

---

## 8. Summary of Findings

1. Pada evaluasi menyeluruh 1.142 gambar uji, pipeline enhancement default M3 **menurunkan seluruh metrik akurasi deteksi utama** dibandingkan citra Original (`mAP@50` turun `0.061783`; `mAP@50-95` turun `0.061501`; `Precision` turun `0.068779`; `Recall` turun `0.060018`).
2. Waktu inferensi GPU pada model `best.pt` antara Original (`3.5806 ms`) dan Enhanced (`3.5249 ms`) hampir identik, namun enhancement menambah beban pra-pemrosesan sebelum inferensi.
3. Meskipun sebagian sampel/kelas secara lokal menunjukkan kenaikan *confidence* atau AP, secara agregat konfigurasi enhancement yang diuji belum memberikan peningkatan performa pada model YOLO11n yang dilatih menggunakan citra Original.

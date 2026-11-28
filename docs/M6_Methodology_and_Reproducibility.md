# M6.3 — Methodology & Reproducibility

Dokumen ini merinci metodologi teknis **WildlifeRescueVision** dan memisahkan secara eksplisit informasi yang terverifikasi dari source code, informasi dari artefak eksperimen, serta aspek yang belum dapat diverifikasi di repositori lokal.

---

## 1. Sumber Informasi Terverifikasi dari Source Code & Konfigurasi

### A. Dataset Preparation & Splitting (`scripts/prepare_dataset_m42.py`)
- **Sumber Data**: 3 dataset Roboflow di `datasets/raw/` (`Endangered Animals In Indonesia`, `OrangUtan – IoT Wild`, `Species Detection`), total 8.761 gambar mentah dan 46 kelas mentah.
- **Normalisasi Kelas**: `Proboscis Monkey` + `Bekantan` $\rightarrow$ `proboscis monkey`; `Sun Bear` + `sun bear` $\rightarrow$ `sun bear`; kelas lain dipertahankan terpisah sehingga menghasilkan **44 kelas final**.
- **Deduplikasi Pra-Split**: Setiap kelompok gambar dengan hash SHA-256 identik (605 kelompok) dipadatkan menjadi 1 representatif deterministik sebelum pembagian split (`7.616` gambar unik), mencegah *cross-split data leakage*.
- **Splitting Deterministik**: Pengurutan berdasarkan string SHA-256, lalu dibagi **70% train** (`5.331`), **15% valid** (`1.143`), dan **15% test** (`1.142`).

### B. Model & Training Configuration (`notebooks/m43_colab_training.ipynb`, `config.py`)
- **Arsitektur**: YOLO11n (`yolo11n.pt` pretrained COCO, 2.607.500 parameter, 6,5 GFLOPs).
- **Parameter Training**: `epochs=50`, `patience=12`, `batch=16`, `imgsz=640`, `device=0` (Colab GPU), `workers=4`, `save=True`, `save_period=10`, `optimizer=auto`.
- **Pembatasan Split**: Training hanya menggunakan `train`, validasi per-epoch hanya menggunakan `valid` untuk memilih `best.pt`. Split `test` tidak diakses pada M4.3.

### C. Image Enhancement Pipeline (`src/enhancement.py`, `config.py`)
Seluruh operasi hanya memodifikasi kanal luminansi **L** pada ruang warna **CIE LAB** (`cv2.COLOR_BGR2LAB`), sedangkan kanal kromatik **a** dan **b** dipertahankan utuh:
1. **Conditional Bilateral Filter**:
   - Estimasi noise pada kanal `L`: $\text{std}(L - \text{GaussianBlur}(L, 3\times 3))$.
   - Diterapkan hanya jika `enable_bilateral=True` dan `noise_estimate > NOISE_THRESHOLD` (`2.0`).
   - Parameter: `d=5`, `sigmaColor=50.0`, `sigmaSpace=50.0`.
2. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**:
   - Diterapkan jika `enable_clahe=True` (default aktif).
   - Parameter: `clipLimit=2.0`, `tileGridSize=(8, 8)`.
3. **Gamma Correction (Opsional)**:
   - Diterapkan melalui 256-entry LUT hanya jika `enable_gamma=True`.
   - Default `EnhancementConfig()`: `enable_gamma=False`, `gamma=1.0` (**tidak aktif pada evaluasi M5.2**).

### D. Evaluation Methodology (`scripts/evaluate_m52.py`)
- **Perbandingan Terkontrol**: Evaluasi menggunakan `model.val(split="test")` Ultralytics pada `models/best.pt` dengan parameter identik untuk kondisi **Original** dan **Enhanced** (`imgsz=640`, `conf=0.25`, label ground truth identik).
- **Definisi Metrik**:
  - **Precision ($P$)**: Proporsi prediksi positif yang benar terhadap seluruh prediksi positif.
  - **Recall ($R$)**: Proporsi objek ground truth yang berhasil dideteksi.
  - **mAP@50**: Mean Average Precision pada ambang IoU $\ge 0{,}50$.
  - **mAP@50-95**: Rata-rata mAP pada rentang ambang IoU `0.50` hingga `0.95` (step `0.05`).
  - **Speed**: Waktu rata-rata per gambar (`preprocess`, `inference`, `postprocess`) dalam milidetik.

### E. Environment Lokal Terverifikasi (`requirements.txt`, `.venv`)
- Python `3.13.14` (Windows 11), `torch==2.15.0+cpu`, `ultralytics==8.4.214`, `opencv-python==5.0.0.93`, `numpy==2.5.4`, `streamlit==1.67.0`.

---

## 2. Informasi Berdasarkan Artefak Eksperimen (Colab / Google Drive)

- **M4.3 Training Output**: Best epoch ke-47 dengan validation Precision `0.826`, Recall `0.861`, mAP@50 `0.8752`, mAP@50-95 `0.6967`.
- **M5.2 Full Test Evaluation**: Dievaluasi pada 1.142 gambar test (1.307 instances) menghasilkan penurunan metrik pada Enhanced (`mAP@50` `0.730089` vs Original `0.791872`), dengan kecepatan inferensi GPU `3.5249 ms` (Enhanced) vs `3.5806 ms` (Original).
- **M5.3 Per-Class Analysis**: Variasi performa per kelas dan status `NaN` untuk 6 kelas tanpa sampel uji.
- **M5.4 Visual Analysis**: 12 sampel kualitatif (jumlah box sama; 7 naik confidence, 5 turun confidence).

---

## 3. Informasi yang Belum Dapat Diverifikasi Secara Lokal

1. **Spesifikasi GPU Aktual Colab**: Tipe GPU spesifik yang dialokasikan Google Colab saat eksekusi M4.3 dan M5.2 (mis. Tesla T4 vs L4) tidak tercatat di repositori lokal karena log `results.csv` / `args.yaml` berada di Google Drive.
2. **Kesetaraan Implementasi M5.4**: Rekonstruksi pipeline enhancement pada M5.4 belum terverifikasi identik baris-per-baris dengan `src/enhancement.py` yang digunakan pada M5.2.
3. **File Mentah M5.2 & M5.3 di Drive**: File JSON/CSV mentah dari `WildlifeRescueVision/M5_2_Full_Evaluation` dan `WildlifeRescueVision/M5_3_Per_Class_Analysis` belum disalin ke direktori `outputs/` lokal.

---

## 4. Status Reproducibility & Batasan Eksperimen

- **Status Reproducibility**: **Tinggi untuk M1–M4.2, M4.5, dan script M5.2** (kode sumber, seed/urutan SHA-256 deterministik, `requirements.txt`, `data.yaml`, dan `models/best.pt` tersedia lengkap di lokal). **Parsial untuk M4.3/M5.2–M5.4** karena artefak log mentah masih berada di Google Drive.
- **Batasan Utama**: 6 kelas tidak memiliki sampel pada split `test`, ketidakseimbangan kelas ekstrem pada data asli, serta tidak dilakukannya pelatihan ulang model menggunakan data *enhanced*.

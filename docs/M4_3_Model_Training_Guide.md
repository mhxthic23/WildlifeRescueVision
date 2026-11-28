# M4.3 — Panduan Model Training & Fine-Tuning (Google Colab)

Dokumen ini mendokumentasikan spesifikasi eksperimen, ketentuan evaluasi, panduan eksekusi training YOLO11n di Google Colab GPU, dan rencana transisi ke **M4.4 (Model Evaluation)**.

---

## 1. Ringkasan Pre-Training Audit & Karakteristik Data

Audit *read-only* telah dilakukan terhadap dataset processed di `datasets/processed/`:

### A. Integritas Dataset & Konfigurasi
- **Konfigurasi YAML**: `datasets/processed/data.yaml` memetakan **44 kelas unik**.
- **Jumlah Gambar Unik**: **7.616 gambar** (0% duplikasi identik SHA-256).
- **Pembagian Split**:
  - `train`: 5.331 gambar (70,0%) — *digunakan untuk optimasi bobot model*.
  - `valid`: 1.143 gambar (15,0%) — *digunakan untuk pemantauan validasi & penentuan checkpoint `best.pt`*.
  - `test`: 1.142 gambar (15,0%) — ***TIDAK disentuh/dievaluasi pada M4.3***; dicadangkan murni untuk Milestone 4.4.
- **Total Bounding Box**: **8.718 box** (seluruh koordinat `0 <= x, y, w, h <= 1` valid).
- **Background Samples**: 7 gambar latar belakang (0 box) di `train` untuk menekan laju *false positive*.
- **Data Leakage**: **0% irisan SHA-256 antar split** (bersih).

### B. Distribusi Kelas & Keterbatasan Evaluasi Kelas Langka
Terdapat ketimpangan distribusi (*class imbalance*) alami dari dataset satwa liar:

1. **Kelas Dominan (Top 5 Head Classes)**:
   - `great argus pheasant`: 956 box (932 gambar)
   - `pig-tailed macaque`: 739 box (533 gambar)
   - `bearded pig`: 601 box (531 gambar)
   - `sun bear`: 470 box (462 gambar)
   - `sambar deer`: 469 box (437 gambar)

2. **Kelas Sangat Langka (Tail Classes $\le$ 10 Box)**:
   - `otter civet`: 1 box (hanya di `train`)
   - `banded linsang`: 2 box (hanya di `train`)
   - `roughneck monitor lizard`: 2 box (hanya di `train`)
   - `pigeon sp`: 2 box (1 di `train`, 1 di `test`)
   - `binturong`: 4 box (2 di `train`, 2 di `test`)
   - `bird sp`: 4 box (2 di `train`, 1 di `valid`, 1 di `test`)
   - `bay cat`: 5 box (4 di `train`, 1 di `valid`)
   - `masked palm civet`: 10 box (6 di `train`, 1 di `valid`, 3 di `test`)
   - `pangolin`: 10 box (9 di `train`, 1 di `valid`)
   - `small-toothed palm civet`: 10 box (7 di `train`, 2 di `valid`, 1 di `test`)

> [!WARNING]
> **Keterbatasan Evaluasi Kelas Langka**:
> Karena beberapa spesies langka (`otter civet`, `banded linsang`, dan `roughneck monitor lizard`) hanya memiliki 1–2 sampel pada data asli, seluruh sampelnya jatuh ke split `train`. Pada split `valid`, metrik AP untuk kelas-kelas ini akan bernilai 0 atau NaN selama pemantauan validasi. Hal ini merupakan keterbatasan bawaan dari data mentah dan bukan kegagalan algoritma training.

---

## 2. Spesifikasi Eksperimen & Batasan Evaluasi M4.3

Training **tidak dilakukan pada laptop lokal** (Intel Celeron N4020, RAM 4 GB, CPU-only), melainkan menggunakan **Google Colab GPU** (NVIDIA Tesla T4 16GB VRAM).

### Ketentuan Metodologi Eksperimen M4.3:
1. **Training Split**: Pelatihan model hanya memanfaatkan split `train` (5.331 gambar).
2. **Validation Split**: Evaluasi internal per-epoch hanya memantau split `valid` (1.143 gambar) untuk menentukan checkpoint `best.pt`.
3. **Test Split Reservation**: Split `test` (1.142 gambar) **sama sekali tidak dievaluasi atau disentuh** selama M4.3 untuk mencegah *data leakage* / *data snooping*.
4. **Penyimpanan Checkpoint**: Checkpoint `best.pt` dan `last.pt` disimpan secara otomatis ke Google Drive.

### Parameter Pelatihan YOLO11n:
| Parameter | Nilai | Alasan / Justifikasi |
|---|---|---|
| **Arsitektur Model** | YOLO11n (`yolo11n.pt`) | Varian teringan YOLO11 (~2,6 juta parameter), optimal untuk inferensi CPU lokal di Streamlit (M5). |
| **Metode Pelatihan** | Transfer Learning / Fine-Tuning | Memanfaatkan bobot pretrained COCO, mempercepat konvergensi visual. |
| **Ukuran Gambar (`imgsz`)** | 640 | Resolusi standar optimal YOLO untuk mempertahankan detail satwa tanpa membebani GPU. |
| **Batch Size** | 16 | Stabil untuk gradient update 44 kelas dan menggunakan ~4–6 GB VRAM di Tesla T4. |
| **Epochs** | 50 | Cukup untuk konvergensi fine-tuning pada 5.331 gambar train. |
| **Patience (Early Stopping)**| 12 | Menghentikan training jika `val/mAP50-95` tidak membaik dalam 12 epoch berturut-turut. |
| **Optimizer** | `auto` (SGD / AdamW) | Learning rate otomatis dengan 3 warmup epochs. |
| **Save Period** | 10 epoch | Menyimpan checkpoint berkala langsung ke Google Drive. |

---

## 3. Langkah Menjalankan Training di Google Colab

> [!NOTE]
> File ZIP dataset `outputs/colab_dataset_m43.zip` (~2 GB) sudah disiapkan dan diunggah ke Google Drive (`MyDrive/WildlifeRescueVision/`). Jangan membuat ulang atau mengompres ulang file ZIP tersebut.

### Langkah 1: Buka & Konfigurasi Google Colab
1. Buka [Google Colab](https://colab.research.google.com/).
2. Pilih tab **Upload** dan unggah file `notebooks/m43_colab_training.ipynb`.
3. Aktifkan GPU: Menu **Runtime** $\rightarrow$ **Change runtime type** $\rightarrow$ Pilih **T4 GPU** $\rightarrow$ Klik **Save**.

### Langkah 2: Eksekusi Notebook Berurutan
- **Cell 1–3**: Verifikasi GPU (`!nvidia-smi`), mount Google Drive, instalasi `ultralytics`.
- **Cell 4–5**: Ekstraksi ZIP ke SSD lokal Colab (`/content/dataset/`) dan pembuatan file `data_colab.yaml`.
- **Cell 6**: Eksekusi fine-tuning model (estimasi: 45–75 menit di GPU T4). Model berlatih pada `train` dan memvalidasi pada `valid`.
- **Cell 7**: Verifikasi keberadaan checkpoint `best.pt` dan `last.pt` di Google Drive. (*Split test tidak dievaluasi*).
- **Cell 8**: Visualisasi grafik kurva loss dan matriks konfusi dari split validasi (`valid`).
- **Cell 9**: Opsi unduh bobot `best.pt` ke komputer lokal.

---

## 4. Lokasi Penyimpanan Checkpoint & Artefak

1. **Google Drive (Penyimpanan Permanen)**:
   - Checkpoint bobot terbaik: `/content/drive/MyDrive/WildlifeRescueVision/runs/yolo11n_m43_wildlife/weights/best.pt`
   - Checkpoint epoch terakhir: `/content/drive/MyDrive/WildlifeRescueVision/runs/yolo11n_m43_wildlife/weights/last.pt`
   - Grafik performa: `results.png`, `confusion_matrix.png`, `F1_curve.png`
   - Log metrik CSV: `results.csv`
2. **Repository Lokal (Setelah Training)**:
   - Salin bobot hasil unduhan ke: `models/best.pt`
   - Salin log dan grafik evaluasi ke: `outputs/training/`

---

## 5. Rencana Evaluasi untuk Milestone 4.4

Setelah training M4.3 selesai dan checkpoint `best.pt` diunduh, **Milestone 4.4** akan mengevaluasi model secara independen:
1. **Pengujian Test Split (1.142 Gambar)**: Menghitung metrik final (mAP@0.50, mAP@0.50:0.95, Precision, Recall) pada data uji yang benar-benar belum pernah dilihat model.
2. **Analisis Disagregasi Per-Kelas**: Membedah disparitas akurasi antara *head classes* vs *tail classes*.
3. **Analisis Confusion Matrix**: Memetakan pola salah deteksi antar spesies serupa.
4. **Benchmarking Latensi CPU Lokal**: Menguji performa waktu inferensi (FPS & ms/frame) pada CPU laptop Intel Celeron N4020 terintegrasi dengan modul enhancement M3.

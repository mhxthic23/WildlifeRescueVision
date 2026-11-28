# M5.2 — Panduan Full Comparative Evaluation di Google Colab GPU

Dokumen ini menjelaskan cara menjalankan evaluasi komparatif **Original vs Enhanced** pada seluruh **1.142 gambar test** menggunakan `scripts/evaluate_m52.py` di Google Colab GPU.

---

## 1. Prasyarat
- File `colab_dataset_m43.zip` sudah tersedia di Google Drive (`MyDrive/WildlifeRescueVision/colab_dataset_m43.zip`).
- Checkpoint `models/best.pt` sudah tersedia (di Google Drive `runs/yolo11n_m43_wildlife/weights/best.pt` atau diunggah ke Colab).
- File `config.py`, `src/enhancement.py`, dan `scripts/evaluate_m52.py` dari repositori lokal.

---

## 2. Langkah Eksekusi di Google Colab

### Langkah 1: Aktifkan Runtime GPU & Mount Drive
```python
!nvidia-smi
from google.colab import drive
drive.mount('/content/drive')
!pip install -q ultralytics opencv-python-headless
```

### Langkah 2: Siapkan Struktur Proyek & Ekstrak Dataset
```python
import os, zipfile

WORK = '/content/WildlifeRescueVision'
os.makedirs(f'{WORK}/datasets/processed', exist_ok=True)
os.makedirs(f'{WORK}/models', exist_ok=True)
os.makedirs(f'{WORK}/src', exist_ok=True)
os.makedirs(f'{WORK}/scripts', exist_ok=True)

# Ekstrak dataset test (dari ZIP M4.3 di Drive)
with zipfile.ZipFile('/content/drive/MyDrive/WildlifeRescueVision/colab_dataset_m43.zip', 'r') as zf:
    zf.extractall(f'{WORK}/datasets/processed')

# Salin best.pt dari Drive ke models/best.pt
!cp /content/drive/MyDrive/WildlifeRescueVision/runs/yolo11n_m43_wildlife/weights/best.pt {WORK}/models/best.pt
```

### Langkah 3: Unggah File Kode Proyek
Unggah 4 file berikut dari repositori lokal ke folder yang sesuai di `/content/WildlifeRescueVision/`:
- `config.py` → `/content/WildlifeRescueVision/config.py`
- `src/__init__.py` → `/content/WildlifeRescueVision/src/__init__.py`
- `src/enhancement.py` → `/content/WildlifeRescueVision/src/enhancement.py`
- `scripts/evaluate_m52.py` → `/content/WildlifeRescueVision/scripts/evaluate_m52.py`

### Langkah 4: Jalankan Full Evaluation (GPU)
```bash
%cd /content/WildlifeRescueVision
!python scripts/evaluate_m52.py --device 0 --batch 16
```

---

## 3. Output yang Dihasilkan
Seluruh hasil evaluasi tersimpan di `outputs/m52/full/`:
- `comparison_summary.json` — Ringkasan konfigurasi, statistik enhancement, metrik Original, Enhanced, dan Delta.
- `comparison_metrics.csv` — Tabel perbandingan metrik siap olah.
- `evaluation_report.md` — Laporan evaluasi Markdown.
- `val_runs/original/` & `val_runs/enhanced/` — Grafik `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png`.

### Simpan Hasil ke Google Drive
```bash
!cp -r /content/WildlifeRescueVision/outputs/m52/full /content/drive/MyDrive/WildlifeRescueVision/m52_results
```

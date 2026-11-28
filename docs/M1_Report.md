# Laporan Milestone 1

## Ringkasan

Fondasi Milestone 1 telah dibuat pada root project yang benar. Git lokal, virtual environment Python 3.13.14 64-bit, konfigurasi dasar, integrasi YOLO nano CPU, dan aplikasi Streamlit upload/preview tersedia.

## Dependency terverifikasi

| Komponen | Versi | Hasil |
|---|---:|---|
| Python | 3.13.14, 64-bit | Lulus |
| PyTorch | 2.15.0+cpu | Lulus |
| torchvision | 0.29.2+cpu | Lulus |
| Ultralytics | 8.4.214 | Lulus import dan model load |
| OpenCV | 5.0.0.93 | Lulus import |
| NumPy | 2.5.4 | Lulus import |
| Streamlit | 1.67.0 | Lulus startup |
| Pillow | 13.0.0 | Lulus import |
| Matplotlib | 3.11.2 | Lulus import |
| Pandas | 3.1.1 | Lulus import |

PyTorch terverifikasi CPU-only: `torch.cuda.is_available()` bernilai `False` dan `torch.version.cuda` bernilai `None`.

## Pengujian

- Sintaks `config.py`, `src/__init__.py`, `src/detection.py`, dan `app.py` lulus `py_compile`.
- Model pretrained `models/yolo11n.pt` berhasil dimuat melalui `src.detection.load_model()`.
- Streamlit berhasil berjalan di `http://127.0.0.1:8501`; halaman menampilkan judul dan komponen upload.
- Prediksi aktual dilakukan pada `datasets/images/orangutan.jpg`. OpenCV berhasil membaca gambar berukuran `1200 x 800 x 3`, dan Pillow juga berhasil memvalidasinya.
- Inference menggunakan `models/yolo11n.pt`, CPU, `imgsz=640`, dan confidence `0.25`.
- Waktu inference aktual: `51,851.469 ms`.
- Tidak ada objek yang terdeteksi pada threshold tersebut. Karena itu tidak ada bounding box, label, atau confidence score yang dapat dilaporkan; hasil ini tidak diubah.
- Visualisasi asli hasil inference tersimpan di `outputs/detection/orangutan_yolo11n_cpu.jpg`; metadata tersimpan di `outputs/detection/orangutan_yolo11n_cpu.json`.

### Pengujian ulang dengan gambar rusa

- Sumber awal: `datasets/images/rusa.webp`, berhasil dibaca Pillow dengan ukuran `640 x 360`.
- Karena format WEBP tidak termasuk format input M1, dibuat salinan JPEG `datasets/images/rusa.jpg`; file WEBP asli tidak diubah.
- Inference menggunakan parameter yang sama: `models/yolo11n.pt`, CPU, `imgsz=640`, confidence `0.25`.
- Waktu loading model: `10,715.760 ms`.
- Waktu inference: `16,328.701 ms`.
- Model menghasilkan satu deteksi kelas COCO `horse` dengan confidence `0.451724`.
- Bounding box `[255.48, 116.74, 349.44, 238.57]` dalam koordinat `xyxy` pada gambar `640 x 360`.
- Visualisasi tersimpan di `outputs/detection/rusa_yolo11n_cpu.jpg`; metadata tersimpan di `outputs/detection/rusa_yolo11n_cpu.json`.
- `deer`/`rusa` bukan kelas bawaan COCO; hasil `horse` adalah keluaran aktual model dan tidak diubah menjadi label rusa.

## Mockup

Mockup pada `assets/reference/` telah diperiksa. Acuan visualnya mencakup tema hijau gelap, aksen oranye, sidebar pengaturan, area upload, kartu tahapan, perbandingan Original/Enhanced, dan tabel hasil. Implementasi visual lengkap ditunda sesuai batas M1.

## Status checklist M1

- [x] Root project benar
- [x] Git lokal diinisialisasi tanpa remote
- [x] Struktur folder dasar dibuat
- [x] `.venv` Python 3.13.14 64-bit dibuat
- [x] Dependency utama terpasang dan diverifikasi
- [x] PyTorch CPU-only terverifikasi
- [x] Ultralytics dapat diimpor
- [x] Model YOLO nano dapat dimuat
- [x] Inference CPU pada satu gambar satwa nyata berhasil dijalankan
- [x] Inference ulang menghasilkan bounding box, label, dan confidence
- [x] Streamlit dapat dijalankan
- [x] Upload dan preview tersedia pada aplikasi
- [x] README dan requirements tersedia
- [x] Mockup diperiksa
- [x] Bounding box, label, dan confidence terdeteksi pada pengujian ulang

Inference M1 dan kriteria keluaran deteksi sudah terbukti berjalan secara nyata pada pengujian ulang. Pengujian orangutan tetap dicatat sebagai hasil negatif, sedangkan gambar rusa menghasilkan label COCO `horse` dengan confidence `0.451724`.


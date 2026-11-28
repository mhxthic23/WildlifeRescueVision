# Laporan Milestone 2 — Pipeline Detection

## Tujuan

M2 membangun alur `upload → validasi → resize maksimal 1280 px → YOLO CPU → visualisasi bounding box → informasi deteksi` tanpa enhancement atau training.

## File dibuat atau diubah

- `src/preprocessing.py` — validasi JPG/JPEG/PNG, pemeriksaan file kosong/rusak, decode OpenCV/Pillow, dan resize aspect ratio.
- `src/detection.py` — `Detection`, `DetectionOutput`, timing model, inference CPU, parsing hasil YOLO, dan visualisasi aktual.
- `app.py` — upload, preview, pesan validasi, tombol deteksi, hasil visual, jumlah objek, kelas, confidence, bounding box, dan waktu.
- `tests/test_preprocessing.py` — enam unit test validasi dan resize.
- `tests/test_detection.py` — dua unit test output detection dan kondisi tanpa objek.
- `tests/__init__.py` — package test.
- `scripts/run_yolo_test.py` — runner M1 diperluas agar menerima path input dan mencatat waktu load model.

Konfigurasi M1, model `models/yolo11n.pt`, dan hasil eksperimen M1 tidak dihapus atau diganti.

## Pipeline

1. Streamlit menerima satu file dengan ekstensi JPG, JPEG, atau PNG.
2. `prepare_image()` memeriksa ekstensi, isi file, Pillow verification, dan decode OpenCV.
3. Sisi terpanjang diubah menjadi maksimal 1280 px menggunakan `INTER_AREA`; gambar kecil tidak diperbesar.
4. `detect_image()` menjalankan model yang sama pada CPU dengan `imgsz=640` dan confidence `0.25`.
5. Bounding box, nama kelas, confidence, jumlah objek, waktu inference, dan gambar `result.plot()` dikembalikan dari output YOLO aktual.
6. Jika tidak ada objek, aplikasi menampilkan pesan informatif tanpa membuat bounding box manual.

## Hasil unit test

Perintah:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Hasil: **8 test lulus** dalam 0,420 detik.

Yang diverifikasi:

- JPG lokal dapat dibaca.
- File kosong dan rusak ditolak.
- WEBP ditolak sebagai format unsupported.
- Resize menjaga aspect ratio dan batas sisi terpanjang.
- Gambar kecil tidak diperbesar.
- Output detection berisi label, confidence, bounding box, dan timing.
- Kondisi tanpa deteksi menghasilkan count `0` tanpa error.

`py_compile` lulus untuk seluruh modul M2 dan `pip check` melaporkan tidak ada dependency rusak.

## Pengujian inference dan Streamlit

Pengujian end-to-end dilakukan di browser lokal pada `http://127.0.0.1:8503` menggunakan `datasets/images/rusa.jpg`.

- Preview berhasil ditampilkan pada ukuran `640 × 360`.
- Hasil deteksi berhasil ditampilkan.
- Jumlah objek: `1`.
- Kelas: `horse`.
- Confidence: `0.451724` atau `0.452` pada UI.
- Bounding box: `[255.48, 116.74, 349.44, 238.57]`.
- Inference pada sesi Streamlit: `10,292.5 ms`.
- Loading model pada sesi Streamlit: `7,826.0 ms`.

Artefak visual dan metadata aktual tersedia pada:

- `outputs/detection/rusa_yolo11n_cpu.jpg`
- `outputs/detection/rusa_yolo11n_cpu.json`

Label `horse` adalah keluaran model. Label tidak diubah menjadi `deer`/`rusa`; `deer` bukan kelas bawaan COCO.

## Kendala

- CPU laptop membuat inference relatif lambat.
- Streamlit men-cache model melalui `st.cache_resource`, sehingga loading model terpisah dari waktu inference.
- Gambar sumber rusa awalnya WEBP. Salinan `rusa.jpg` digunakan untuk mematuhi batas format M2; file WEBP asli tetap dipertahankan.

## Status kriteria M2

- [x] Audit kode dan konfigurasi M1.
- [x] Validasi JPG, JPEG, PNG.
- [x] Penanganan file kosong, rusak, dan format unsupported.
- [x] Resize maksimal 1280 px dengan aspect ratio.
- [x] YOLO11n CPU dengan `imgsz=640`.
- [x] Confidence diambil dari `config.py`.
- [x] Bounding box, class name, confidence, jumlah objek, dan waktu inference.
- [x] Visualisasi hasil YOLO aktual.
- [x] Kondisi tanpa deteksi ditangani.
- [x] Integrasi upload, preview, tombol deteksi, dan hasil Streamlit.
- [x] Unit test lokal tanpa unduhan internet.
- [x] `pip check`, sintaks, dan aplikasi Streamlit terverifikasi.
- [x] Tidak ada training, enhancement, atau pekerjaan M3–M5.

M2 selesai. Pengembangan berhenti di sini menunggu persetujuan untuk milestone berikutnya.


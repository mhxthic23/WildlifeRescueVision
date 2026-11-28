# SOFTWARE DEVELOPMENT LIFE CYCLE (SDLC)
# WILDLIFE RESCUE VISION
### Computer Vision-Based Wildlife Detection with Noise-Aware Image Enhancement for Hazy and Smoky Images
------------------------------------------------------------------------
## 1. IDENTITAS DAN DESKRIPSI PROYEK
**Nama Proyek:** Wildlife Rescue Vision
**Jenis Proyek:** Personal Project -- Artificial Intelligence & Computer Vision
**Platform:** Desktop Web Application
**Teknologi Utama:** Python, OpenCV, YOLO (nano), Streamlit, Google Colab
**Model Pengembangan:** Incremental Software Development Life Cycle (SDLC)
**Deskripsi:**
Wildlife Rescue Vision adalah aplikasi Computer Vision untuk membantu mendeteksi satwa liar pada citra berkondisi visual kurang optimal (kabut dan asap). Aplikasi mengintegrasikan **pipeline enhancement ringan** (Noise Suppression Filter, CLAHE, Gamma Correction) dengan **Object Detection YOLO**, lalu membandingkan hasil deteksi antara citra asli dan citra yang telah ditingkatkan kualitasnya.
------------------------------------------------------------------------
# 2. LATAR BELAKANG PERMASALAHAN
Pemantauan satwa liar di kawasan hutan dan konservasi sering terkendala kualitas citra akibat kabut, asap, pencahayaan rendah, dan jarak pengambilan gambar. Kondisi ini mengurangi kejelasan karakteristik visual satwa dan menurunkan akurasi deteksi objek berbasis Deep Learning.
### Identifikasi Permasalahan
1. Kualitas citra satwa menurun akibat kabut dan asap (kontras rendah).
2. Objek satwa kehilangan detail visual sehingga lebih sulit dikenali.
3. Model Object Detection mengalami penurunan akurasi pada citra berkualitas rendah.
4. Peningkatan kontras (CLAHE) pada citra datar ikut **memperkuat noise**, yang berpotensi memicu deteksi palsu.
### Solusi yang Ditawarkan
Aplikasi dengan empat komponen utama:
- **Noise Suppression Filter:** meredam noise sebelum kontras dinaikkan, aktif hanya bila noise terukur melewati ambang.
- **Image Enhancement:** CLAHE (kontras lokal) dan Gamma Correction (kecerahan).
- **Object Detection:** mendeteksi satwa menggunakan YOLO nano.
- **Comparative Visualization:** membandingkan hasil deteksi citra asli dan citra enhanced.
------------------------------------------------------------------------
# 3. BATASAN DAN RUANG LINGKUP PROYEK
### A. Input Sistem
- Format JPG, JPEG, dan PNG.
- Citra satwa liar kondisi normal, berkabut, atau berasap.
- Pemrosesan **satu gambar dalam satu waktu**.
- Sisi terpanjang gambar dibatasi (default 1280 px) untuk menjaga memori.
### B. Image Enhancement
Pipeline versi awal (seluruhnya diproses pada **kanal L ruang warna LAB**):
| Tahap | Metode | Fungsi | Sifat |
|---|---|---|---|
| 1 | Resize | Membatasi ukuran agar tahap berikutnya ringan | Wajib |
| 2 | Bilateral Filter | Meredam noise sebelum kontras dinaikkan (menjaga tepi) | Kondisional (aktif bila noise > ambang) |
| 3 | CLAHE | Meningkatkan kontras lokal | Wajib pada mode Enhanced |
| 4 | Gamma Correction (LUT) | Menyesuaikan kecerahan | Opsional |
Varian pembanding untuk evaluasi (ablation):
| Varian | Pipeline |
|---|---|
| V0 | Original |
| V1 | CLAHE |
| V2 | Gamma |
| V3 | Filter + CLAHE |
| V4 | Filter + CLAHE + Gamma |
**Alasan filter ditempatkan sebelum CLAHE:** CLAHE merenggangkan perbedaan kecil intensitas; pada citra berkabut yang datar, perbedaan kecil itu sebagian besar adalah noise. Filter mencegah noise tersebut diperkuat menjadi butiran yang dapat terbaca sebagai tekstur palsu oleh YOLO.
Dehazing (mis. Dark Channel Prior) menjadi pengembangan lanjutan.
### C. Object Detection
- YOLO ukuran **nano** (mis. YOLOv8n / YOLO11n) sebagai model awal.
- Parameter identik untuk citra asli dan enhanced (`imgsz=640`, `conf`, `iou` sama).
- Berjalan di **CPU**; training dan fine-tuning dilakukan di Google Colab.
- Deteksi dibatasi pada kelas satwa yang tersedia di dataset.
- Hasil: bounding box, label objek, dan confidence score.
### D. Output Sistem
- Citra asli dan citra enhanced.
- Hasil deteksi pada masing-masing citra.
- Jumlah objek dan confidence score.
- Status filter (aktif/dilewati) beserta nilai estimasi noise.
- Waktu pemrosesan per tahap.
- Perbandingan hasil deteksi.
### E. Hal yang Tidak Termasuk dalam Versi Awal
- Deteksi real-time, integrasi CCTV/drone langsung.
- Pelacakan pergerakan satwa.
- Identifikasi spesies di luar dataset.
- Peringatan otomatis ke petugas, pengiriman koordinat GPS.
- Keputusan penyelamatan otomatis.
- Filter berat (Non-Local Means) dan dehazing (pengembangan lanjutan).
------------------------------------------------------------------------
# 4. KEBUTUHAN FUNGSIONAL DAN NONFUNGSIONAL
### A. Kebutuhan Fungsional
| Kode | Fitur | Deskripsi |
|---|---|---|
| FR-01 | Upload Image | Pengguna mengunggah gambar |
| FR-02 | Image Validation | Memeriksa format, ukuran, dan keterbacaan file |
| FR-03 | Image Preview | Menampilkan gambar yang diunggah (sudah di-resize) |
| FR-04 | Noise Estimation & Filter | Mengestimasi noise; menjalankan Bilateral Filter bila melewati ambang |
| FR-05 | Image Enhancement | Memproses citra dengan CLAHE dan (opsional) Gamma Correction |
| FR-06 | Object Detection | Menjalankan YOLO pada citra asli dan enhanced |
| FR-07 | Detection Result | Menampilkan bounding box dan label satwa |
| FR-08 | Comparison | Membandingkan hasil deteksi citra asli dan enhanced |
| FR-09 | Statistics | Menampilkan jumlah objek, confidence, status filter, dan waktu proses |
| FR-10 | Parameter Control | Sidebar untuk memilih tahap (filter, CLAHE, Gamma) dan mengatur `clipLimit`, `gamma`, `conf` |
| FR-11 | Download Result | Mengunduh gambar hasil pemrosesan |
### B. Kebutuhan Nonfungsional
1. Antarmuka sederhana dan mudah digunakan.
2. Mendukung format JPG, JPEG, dan PNG.
3. Berjalan di **CPU** tanpa GPU, dengan RAM 4 GB.
4. Pemrosesan bertahap, satu gambar per waktu, dan variabel antara dilepas setelah dipakai.
5. Informasi jelas bila gambar tidak dapat diproses.
6. Batas ukuran file dan dimensi gambar (resize otomatis).
7. Waktu proses target: tahap enhancement < 0,5 detik; total per gambar (dua kali YOLO) beberapa detik pada CPU.
8. Hasil pemrosesan di-*cache* agar parameter yang tidak berubah tidak dihitung ulang.
------------------------------------------------------------------------
# 5. KONFIGURASI HARDWARE
### Spesifikasi Perangkat Pengembangan
| Komponen | Spesifikasi |
|---|---|
| Laptop | ASUS VivoBook X409MA |
| Processor | Intel Celeron N4020 |
| CPU | 2 Core |
| RAM | 4 GB |
| GPU | Perlu verifikasi melalui Device Manager atau DXDiag (diasumsikan GPU terintegrasi, tidak dipakai untuk komputasi) |
| Operating System | Windows 11 Home 64-bit |
| Arsitektur | 64-bit |
### Strategi Penyesuaian terhadap Hardware
| Keterbatasan | Strategi |
|---|---|
| Tanpa GPU | YOLO nano, `device="cpu"`, `imgsz=640`; training di Google Colab |
| RAM 4 GB | Satu gambar per proses, batas sisi 1280 px, lepas variabel antara |
| CPU 2 core | Enhancement hanya di kanal L; filter ringan; YOLO hanya dijalankan pada citra yang dibutuhkan |
| Penyimpanan | Dataset besar di cloud, laptop hanya menyimpan subset kecil |
------------------------------------------------------------------------
# 6. KONFIGURASI SOFTWARE DAN DEVELOPMENT TOOLS
| Software / Library | Versi atau Konfigurasi | Fungsi |
|---|---|---|
| Windows | Windows 11 64-bit | Sistem operasi |
| Visual Studio Code | Stable terbaru | Code editor |
| Python | 3.11.x 64-bit | Bahasa pemrograman |
| Git | Stable terbaru | Version control |
| OpenCV | Versi kompatibel | Resize, konversi warna, bilateral filter, CLAHE, LUT |
| NumPy | Versi kompatibel | Operasi array/matriks citra |
| Ultralytics | Versi stabil | Framework YOLO |
| PyTorch | Versi **CPU-only** | Deep Learning (lebih kecil dan ringan dipasang) |
| Streamlit | Versi kompatibel | Web application, `st.cache_data` |
| Matplotlib | Versi kompatibel | Visualisasi |
| Pillow | Versi kompatibel | Manipulasi gambar |
| Pandas | Versi kompatibel | Pengolahan data evaluasi |
| Google Colab | Cloud notebook | Training dan evaluasi |
### Ekstensi Visual Studio Code
| Ekstensi | Publisher | Kegunaan | Prioritas |
|---|---|---|---|
| Python | Microsoft | Menjalankan Python | Wajib |
| Pylance | Microsoft | Autocomplete dan pemeriksaan kode | Wajib |
| Jupyter | Microsoft | Menjalankan notebook | Opsional |
| GitLens | GitKraken | Riwayat perubahan kode | Opsional |
------------------------------------------------------------------------
# 7. ARSITEKTUR SISTEM
### A. Alur Utama
```
INPUT IMAGE
    ↓
VALIDASI (format, ukuran, keterbacaan)
    ↓
RESIZE (sisi terpanjang ≤ 1280 px)  ──► simpan sebagai ORIGINAL
    ↓
ENHANCEMENT  (BGR → LAB → kanal L)
    ├─ Estimasi noise
    ├─ Bilateral Filter   (jika noise > ambang)
    ├─ CLAHE
    └─ Gamma (opsional, LUT)
    → gabung kanal A,B → LAB → BGR = ENHANCED
    ↓
┌────────────────────────┬────────────────────────┐
│ ORIGINAL               │ ENHANCED               │
│ YOLO (cache)           │ YOLO                   │
└───────────┬────────────┴───────────┬────────────┘
            └────────────┬───────────┘
                         ↓
              COMPARATIVE ANALYSIS
                         ↓
                 RESULT DASHBOARD
                         ↓
                   DOWNLOAD RESULT
```
### B. Penjelasan Komponen
**1. Input Image** — Pengguna mengunggah satu gambar.
**2. Image Validation** — Memeriksa ekstensi, ukuran file, dan apakah file dapat di-decode. Gagal → pesan kesalahan.
**3. Resize** — Membatasi sisi terpanjang agar semua tahap berikutnya memproses piksel lebih sedikit (`INTER_AREA`). Hasilnya menjadi citra *Original* untuk perbandingan.
**4. Image Enhancement** — Konversi BGR→LAB dilakukan **sekali**; seluruh operasi berjalan pada kanal L sehingga warna satwa (kanal A, B) tidak bergeser dan beban sekitar 3× lebih ringan dibanding memproses tiga kanal.
- *Estimasi noise:* simpangan baku selisih kanal L terhadap versi Gaussian 3×3.
- *Bilateral Filter* (`d=5`): redam noise sambil menjaga tepi; **dilewati** bila noise di bawah ambang.
- *CLAHE:* kontras lokal (`clipLimit≈2.0`, `tileGridSize=(8,8)`).
- *Gamma:* disesuaikan lewat Look-Up Table (256 nilai).
**5. Object Detection** — Model dan parameter YOLO yang sama dipakai untuk citra asli dan enhanced. Hasil deteksi citra asli di-*cache*, sehingga mengubah parameter enhancement tidak mengulang YOLO untuk citra asli.
**6. Comparative Analysis** — Membandingkan:
- Jumlah objek terdeteksi dan rata-rata confidence.
- Bounding box.
- Status filter dan estimasi noise.
- Waktu proses per tahap.
- Bila ada anotasi: IoU, precision, recall, mAP.
**7. Result Dashboard** — Visualisasi hasil dan statistik.
**8. Download Result** — Mengunduh gambar hasil.
### C. Pengolahan Citra yang Dipakai
| Teknik | Fungsi | Dipakai |
|---|---|---|
| Representasi citra sebagai matriks (NumPy/OpenCV) | Dasar seluruh pemrosesan | Ya |
| Validasi file | Pemeriksaan masukan | Ya |
| Resize (transformasi geometri, penskalaan) | Efisiensi memori dan waktu | Ya |
| Konversi warna BGR↔RGB↔LAB | Tampilan benar; memisahkan kecerahan dari warna | Ya |
| Bilateral Filter | Meredam noise sebelum CLAHE | Ya (kondisional) |
| CLAHE | Kontras lokal | Ya |
| Gamma Correction | Kecerahan | Ya (opsional) |
| Pra-pemrosesan YOLO (letterbox, normalisasi) | Dikerjakan otomatis Ultralytics | Ya |
| Grayscale sebagai input, morfologi, corner/line/edge detection | — | Tidak |
------------------------------------------------------------------------
# 8. STRUKTUR FOLDER PROYEK
```
Wildlife-Rescue-Vision/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── preprocessing.py     # validasi, resize
│   ├── enhancement.py       # estimasi noise, filter, CLAHE, Gamma
│   ├── detection.py         # integrasi YOLO
│   └── evaluation.py        # metrik, perbandingan varian
│
├── models/
│   └── best.pt
│
├── datasets/
│   ├── images/
│   └── labels/
│
├── outputs/
│   ├── enhanced/
│   └── detection/
│
├── assets/
│   └── logo.png
│
└── notebooks/
    ├── 01_data_preprocessing.ipynb
    ├── 02_model_training.ipynb
    ├── 03_model_evaluation.ipynb
    └── 04_ablation_enhancement.ipynb   # perbandingan V0–V4
```
Keterangan: `app.py` berisi UI Streamlit dan caching; `preprocessing.py` validasi dan resize; `enhancement.py` seluruh tahap enhancement; `detection.py` pemanggilan YOLO; `evaluation.py` metrik dan ablation; `best.pt` model hasil training; notebook dijalankan di Google Colab. Dataset besar disimpan di cloud, lokal hanya subset.

------------------------------------------------------------------------
# 9. KONSEP DESAIN ANTARMUKA
### A. Dashboard
Identitas aplikasi dan penjelasan singkat alur.
### B. Sidebar (Kontrol)
- Checkbox: Filter, CLAHE, Gamma.
- Slider: `clipLimit`, `gamma`, ambang noise, `conf`.
### C. Image Upload
Unggah citra satwa; tampilkan pesan bila validasi gagal.
### D. Enhancement & Detection
Menampilkan Original, Enhanced, serta hasil deteksi masing-masing. Terdapat penanda *Filter: aktif/dilewati* beserta nilai noise.
### E. Comparison Result
Jumlah objek, confidence, perbandingan deteksi, waktu proses per tahap, dan tombol unduh.
------------------------------------------------------------------------
# 10. RENCANA PENGEMBANGAN (INCREMENTAL)
| Increment | Cakupan | Keluaran |
|---|---|---|
| 1 | Upload, validasi, resize, YOLO pada citra asli, tampilan hasil | Pipeline deteksi dasar berjalan |
| 2 | CLAHE dan Gamma pada kanal L, perbandingan asli vs enhanced | Fitur enhancement inti |
| 3 | Estimasi noise, Bilateral Filter kondisional, varian V0–V4, sidebar kontrol | Fitur filter dan ablation |
| 4 | Statistik, evaluasi (IoU, precision, recall, mAP), caching, download | Dashboard dan evaluasi lengkap |
| 5 (lanjutan) | Dehazing, fine-tuning dengan data berkabut | Pengembangan opsional |

Tiap increment melewati: analisis → desain → implementasi → pengujian → evaluasi.
------------------------------------------------------------------------
# 11. PENGUJIAN DAN EVALUASI
### A. Pengujian Fungsional (Black Box)
Upload format valid/tidak valid, file rusak, gambar terlalu besar, filter aktif/dilewati, unduh hasil.
### B. Pengujian Performa (di perangkat target)
Ukur dengan `time.perf_counter()`: waktu resize, filter, CLAHE, Gamma, YOLO, serta penggunaan RAM. Tujuannya memastikan sistem berjalan stabil di Celeron N4020 / 4 GB.
### C. Evaluasi Enhancement dan Deteksi
| Metrik | Kegunaan |
|---|---|
| Estimasi noise (std pada area datar) | Menilai efek filter terhadap CLAHE |
| Jumlah deteksi, rata-rata confidence | Perbandingan cepat |
| False positive | Menilai dampak noise |
| IoU, Precision, Recall, mAP@0.5 | Akurasi deteksi pada dataset uji beranotasi |
Ablation: bandingkan V0–V4 pada dataset uji yang sama. Jika Filter+CLAHE lebih baik dari CLAHE saja (noise dan false positive turun tanpa menurunkan recall), filter terbukti bermanfaat; bila tidak, hasil tersebut dilaporkan sebagai temuan.
------------------------------------------------------------------------
# 12. RISIKO DAN MITIGASI
| Risiko | Mitigasi |
|---|---|
| Waktu YOLO di CPU lambat | YOLO nano, `imgsz=640`, cache hasil citra asli |
| RAM 4 GB tidak cukup | Batas resize, satu gambar per proses, lepas variabel antara |
| Filter meratakan detail bulu | Filter ringan (`d=5`), kondisional, dibuktikan lewat ablation |
| Ambang noise tidak tepat | Kalibrasi dengan sampel gambar bersih dan berkabut; ambang dapat diatur di sidebar |
| Kelas satwa tidak tercakup model pretrained | Fine-tuning di Colab dengan dataset satwa dan sertakan citra berkabut |
| Confidence naik tapi belum tentu akurat | Nilai berdasarkan mAP dan recall, bukan confidence saja |
------------------------------------------------------------------------
# 13. DEFINITION OF DONE
- [ ] Pipeline Resize → Filter (kondisional) → CLAHE → Gamma (opsional) → YOLO berjalan di CPU.
- [ ] Perbandingan asli vs enhanced tampil di dashboard dengan statistik dan waktu proses.
- [ ] Ablation V0–V4 selesai dan hasilnya terdokumentasi.
- [ ] Aplikasi stabil pada laptop target (Celeron N4020, 4 GB RAM).
- [ ] Pesan error jelas untuk gambar tidak valid.
- [ ] README, `requirements.txt`, dan laporan hasil evaluasi tersedia.
------------------------------------------------------------------------
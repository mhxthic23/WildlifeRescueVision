# M7.1 — UI/UX Audit Based on Existing Mockup

Dokumen ini berisi hasil audit *read-only* terhadap antarmuka aplikasi `app.py` dibandingkan dengan referensi mockup resmi pada `assets/reference/`, serta rencana implementasi **UI/UX Redesign (M7.2)**, **Webcam Integration (M8)**, dan **Integration & Testing (M9)**.

---

## 1. Mockup Inventory (`assets/reference/`)

| File | Layar | Kondisi Sidebar |
|---|---|---|
| `01 Upload.png` | Screen 1 — Upload Citra | Terbuka |
| `01 Upload — Sidebar tertutup.png` | Screen 1 — Upload Citra | Tertutup |
| `02 Enhancement.png` | Screen 2 — Pratinjau Enhancement | Terbuka |
| `02 Enhancement — Sidebar tertutup.png` | Screen 2 — Pratinjau Enhancement | Tertutup |
| `03 Hasil Deteksi.png` | Screen 3 — Hasil Deteksi & Perbandingan | Terbuka |
| `03 Hasil Deteksi — Sidebar tertutup.png` | Screen 3 — Hasil Deteksi & Perbandingan | Tertutup |

---

## 2. Mockup Design Analysis

- **Alur 3 Layar Berurutan**:
  1. **01 Upload**: Zona *drag-and-drop* bergaris putus-putus, 3 kartu langkah (`1 Validasi`, `2 Enhancement`, `3 Deteksi`), tombol `"Proses gambar"` (nonaktif sebelum ada gambar).
  2. **02 Enhancement**: Pill info file (`nama | W × H`) dan status filter (`Filter: aktif (noise X > ambang Y)`), pratinjau berdampingan **Original** vs **Enhanced**, 5 kartu metrik waktu (`Resize`, `Filter`, `CLAHE`, `Gamma`, `Total`), tombol `"Jalankan deteksi"` dan `"Ganti gambar"`.
  3. **03 Hasil Deteksi**: Hasil deteksi berdampingan dengan jumlah objek di kanan atas tiap gambar (`X objek`), tabel **Perbandingan** (`Metrik | Original | Enhanced | Selisih` untuk `Jumlah objek`, `Rata-rata confidence`, `Waktu YOLO (CPU)`, `Waktu enhancement`), serta tombol `"Unduh hasil"` dan `"Proses gambar lain"`.
- **Sidebar (`Pengaturan`)**:
  - Branding `W` + `"Wildlife Rescue Vision"`, subbagian `"Tahap pengolahan"` (3 checkbox: `Filter noise (kondisional)`, `CLAHE`, `Gamma Correction`), 4 slider (`clipLimit (CLAHE)`, `Gamma`, `Ambang noise`, `Confidence YOLO`), dan footer `"Model: YOLO nano | CPU only"`.
- **Palet & Tipografi**:
  - Latar utama `#071B16`, sidebar `#0D2821`, permukaan kartu `#142B24` dengan border tipis `#2B453C`, aksen utama oranye-amber `#F5A15D`, teks utama `#EDF4E8`, teks sekunder `#9CB0A6`.

---

## 3. Current Application Architecture

- **Framework & Entry Point**: Streamlit (`streamlit==1.67.0`) pada `app.py`.
- **Alur Saat Ini**: Halaman tunggal vertikal (`st.file_uploader` $\rightarrow$ preview 1 gambar $\rightarrow$ tombol tunggal `"Jalankan enhancement & deteksi"` $\rightarrow$ hasil deteksi & daftar teks detail).
- **Pipeline Backend**:
  - `src/preprocessing.py`: `prepare_image()` (validasi JPG/JPEG/PNG, decode OpenCV, resize maks `1280 px`).
  - `src/enhancement.py`: `enhance_image()` (kanal `L` pada CIE LAB: Bilateral kondisional, CLAHE, Gamma opsional).
  - `src/detection.py`: `load_model_timed()`, `detect_image()` (model-agnostic, membaca `result.names` langsung).
  - `config.py`: konstanta default M1–M3 serta `MODEL_PATH` (`yolo11n.pt`) dan `WILDLIFE_MODEL_PATH` (`best.pt`) dari M4.5.

---

## 4. UI/UX Gap Analysis

| Component | Mockup Design | Current Implementation | Required Changes |
|---|---|---|---|
| **Alur Layar** | 3 tahap berurutan (`Upload` $\rightarrow$ `Enhancement` $\rightarrow$ `Hasil Deteksi`) dengan `st.session_state` | 1 halaman vertikal; enhancement & deteksi digabung dalam 1 klik | Terapkan state machine 3 tahap (`upload`, `enhancement`, `results`) |
| **Sidebar — Confidence** | Slider `Confidence YOLO` (`0.25`) | Teks statis `st.sidebar.write("Confidence: 0.25")` | Ubah menjadi `st.sidebar.slider` dan teruskan ke `detect_image(..., confidence=...)` |
| **Sidebar — Model** | Footer `Model: YOLO nano \| CPU only` | Radio dual-model M4.5 (`best.pt` 44 kelas & `yolo11n.pt` COCO) | Pertahankan selector dual-model M4.5 & tampilkan info model aktif di footer |
| **Screen 1 — Upload** | Dropzone dashed amber, ikon `↑`, 3 kartu step, tombol `"Proses gambar"` disabled saat kosong | `st.file_uploader` standar tanpa kartu step maupun tombol proses awal | Styling dropzone kustom + 3 kartu langkah (`1 Validasi`, `2 Enhancement`, `3 Deteksi`) |
| **Screen 2 — Enhancement** | Pill info file & status filter, preview 2 kolom, 5 kartu timing (`Resize`, `Filter`, `CLAHE`, `Gamma`, `Total`), tombol `"Jalankan deteksi"` & `"Ganti gambar"` | Tidak ada layar pratinjau enhancement terpisah; tidak ada rincian waktu per tahap | Tambah tahap 2 sebelum deteksi + ukur durasi per tahap enhancement |
| **Screen 3 — Hasil Deteksi** | Header dengan jumlah objek, tabel `Perbandingan` (`Original \| Enhanced \| Selisih`), tombol `"Unduh hasil"` & `"Proses gambar lain"` | 2 gambar + `st.metric` + list teks detail deteksi; belum ada tabel selisih & tombol unduh/reset | Tambah tabel perbandingan terstruktur, tombol unduh hasil (ZIP/JSON/gambar), dan reset |
| **Visual Theme** | Dark forest `#071B16`, kartu `#142B24`, aksen `#F5A15D`, responsif saat sidebar tertutup | CSS minimal (`.stApp`, `[data-testid="stSidebar"]`, `.stButton`) | Lengkapi CSS untuk kartu, pill status, tabel perbandingan, dan dropzone |

---

## 5. Webcam Feasibility & Planning

- **Kelayakan Teknis**: `streamlit==1.67.0` sudah menyediakan `st.camera_input()` secara native tanpa instalasi library tambahan (kompatibel penuh dengan Python 3.13.14 dan perangkat RAM 4 GB).
- **Integrasi Pipeline**: Output `st.camera_input()` berupa objek file-like (`BytesIO` dengan atribut `.name` `.jpg`/`.png`) yang kompatibel langsung dengan `prepare_image()`, `enhance_image()`, dan `detect_image()` tanpa duplikasi kode.
- **Alur Fitur Kamera**:
  1. Pada **Screen 1**, sediakan pilihan sumber input: **Unggah Gambar** (`st.file_uploader`) atau **Kamera / Webcam** (`st.camera_input`).
  2. Pengguna melihat *live preview* kamera, mengambil foto (*Capture*), dan dapat mengulang (*Retake* / *Clear photo*).
  3. Foto hasil tangkapan diproses oleh `prepare_image()` dan langsung masuk ke **Screen 2 (Enhancement)** $\rightarrow$ **Screen 3 (Hasil Deteksi)**.
- **Penanganan Error & Izin**: Tangani kondisi izin kamera ditolak browser, tidak ada perangkat kamera, atau akses non-HTTPS/non-localhost dengan pesan informatif dan opsi kembali ke mode unggah file.

---

## 6. Implementation Roadmap

### M7.2 — UI/UX Redesign
- **File terdampak**: `app.py` (utama), `src/enhancement.py` / `src/preprocessing.py` (hanya bila perlu menambah field durasi per tahap secara non-breaking), `tests/` (unit test tambahan jika ada helper baru).
- **Urutan implementasi**:
  1. Terapkan CSS tema gelap forest & komponen kartu/pill/tabel sesuai mockup `assets/reference/`.
  2. Tambahkan `st.sidebar.slider` untuk `Confidence YOLO` dan pertahankan dual-model selector M4.5.
  3. Implementasikan state machine 3 tahap (`Upload` $\rightarrow$ `Enhancement` $\rightarrow$ `Hasil Deteksi`) dengan tombol navigasi (`Proses gambar`, `Jalankan deteksi`, `Ganti gambar`, `Proses gambar lain`, `Unduh hasil`).

### M8 — Webcam Integration
- Tambahkan tab/toggle sumber input (`Unggah File` vs `Kamera`) pada Screen 1 menggunakan `st.camera_input()`.
- Hubungkan foto tangkapan ke `prepare_image()` dengan fallback ekstensi bila nama file kamera tidak berakhiran standar, serta dukungan *retake* dan penanganan error izin/perangkat.

### M9 — Integration & Testing
- Uji end-to-end alur Upload (JPG/PNG) dan alur Webcam (Capture, Retake, Analyze) dengan model `best.pt` dan `yolo11n.pt`.
- Verifikasi responsivitas tampilan pada mode sidebar terbuka dan sidebar tertutup.
- Jalankan seluruh suite regression unit tests (`unittest discover tests`) dan `py_compile`.

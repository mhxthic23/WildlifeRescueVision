# Rencana 5 Milestone: Wildlife Rescue Vision

Rekomendasi pembagian milestone untuk satu developer yang baru belajar YOLO dan Streamlit, dengan laporan progres rutin ke dosen.

## Rekomendasi: 5 milestone

Kondisi yang ada menarik ke dua arah, sehingga jawabannya berada di tengah antara versi 7 milestone dan versi 4 milestone.

| Kondisi | Condong ke |
|---|---|
| Pertama kali pakai YOLO/Streamlit, masih belajar | 7 (butuh tahap kecil dan waktu belajar) |
| Dosen minta laporan progres rutin | 7 (butuh banyak titik laporan) |
| Satu developer | 4 (hindari administrasi berlebihan) |
| Deadline cukup jelas | 4 (tidak perlu terlalu longgar) |

Karena masih belajar, bagian awal sebaiknya dipecah supaya kesalahan setup tidak menumpuk. Karena hanya satu developer, bagian akhir cukup digabung.

## Daftar milestone

| M | Nama | Isi | Bahan laporan ke dosen | Estimasi* |
|---|---|---|---|---|
| M1 | Fondasi dan belajar | Repo, environment, `config.py`; YOLO memprediksi 1 gambar; Streamlit "hello" dengan upload gambar | Screenshot hasil deteksi pertama | 2-3 hari |
| M2 | Pipeline deteksi | Validasi, resize, `detect()`, UI upload → hasil, unit test validasi | Demo upload → deteksi, daftar kasus error yang ditolak | 2-3 hari |
| M3 | Enhancement | LAB, estimasi noise, filter kondisional, CLAHE, Gamma, benchmark waktu | Gambar sebelum-sesudah dan tabel waktu tiap tahap | 2-3 hari |
| M4 | Dataset dan evaluasi | Dataset uji, fine-tuning di Colab, ablation V0-V4, kalibrasi ambang | Tabel hasil ablation dan jawaban pertanyaan penelitian | 4-6 hari |
| M5 | Aplikasi dan rilis | Dashboard, sidebar, cache, error handling, uji RAM, README | Aplikasi final, dokumentasi, demo | 3-4 hari |

*Perkiraan kerja efektif, sudah memasukkan waktu belajar. Total sekitar 13-19 hari.

## Alasan pembagian

- **M1 dipisah** karena ini pertama kali memakai YOLO dan Streamlit. Kesalahan instalasi (PyTorch, versi library, path model) hampir pasti muncul, dan lebih baik ketahuan di tahap yang kecil.
- **M2 dan M3 tetap dipisah** karena deteksi dan enhancement adalah dua topik berbeda. YOLO bisa dibuktikan beres sebelum variabel baru ditambahkan.
- **M4 digabung** (dataset dan evaluasi) karena keduanya satu rangkaian dan memang membutuhkan waktu paling lama.
- **M5 digabung** (aplikasi dan rilis) karena ini kerja satu orang dan tidak butuh pemisahan formal.
- **Setiap milestone punya bahan demo yang jelas**, sehingga laporan progres ke dosen langsung tersedia tanpa kerja ekstra.

## Tiga hal yang perlu dijaga

1. **Cari dataset sejak M1.** Ini risiko terbesar dan tidak bergantung pada milestone lain.
2. **Sisihkan 20-30% waktu** di M1-M2 untuk belajar dan menyelesaikan error.
3. **Jangan korbankan M4.** Jika waktu mepet, kurangi kelengkapan UI di M5, bukan ablation.

# Laporan Milestone 3 — Image Enhancement

## Tujuan

M3 menambahkan pipeline enhancement berbasis LAB tanpa mengubah citra Original, lalu menjalankan deteksi YOLO dengan konfigurasi yang sama pada Original dan Enhanced.

## File dibuat atau diubah

- `src/enhancement.py` — estimasi noise, conditional Bilateral Filter, CLAHE kanal L, Gamma LUT, dan metadata enhancement.
- `config.py` — default threshold noise, parameter bilateral, CLAHE, dan gamma.
- `app.py` — kontrol enhancement dan perbandingan Original/Enhanced.
- `tests/test_enhancement.py` — enam unit test M3.
- `scripts/run_m3_test.py` — runner inference M3 aktual dan penyimpanan artefak perbandingan.
- `docs/M3_Report.md` — laporan ini.

Implementasi M1/M2, model YOLO11n, hasil eksperimen sebelumnya, dan pipeline validasi/detection tetap dipertahankan.

## Alur enhancement

1. Input BGR disalin agar Original tidak berubah.
2. BGR dikonversi ke LAB.
3. Noise diestimasi pada kanal L menggunakan simpangan baku residual `L - GaussianBlur(L, 3x3)`.
4. Bilateral Filter hanya diterapkan jika kontrol aktif dan estimasi noise melewati threshold.
5. CLAHE diterapkan pada kanal L jika kontrol aktif.
6. Gamma Correction opsional diterapkan pada kanal L menggunakan LUT 256 nilai.
7. Kanal L hasil proses digabung dengan kanal a/b asli, lalu dikonversi kembali ke BGR.

Estimasi noise adalah indikator residual yang reproducible, bukan pengukuran noise absolut.

## Parameter default

- Noise threshold: `2.0`
- Bilateral: `d=5`, `sigmaColor=50`, `sigmaSpace=50`
- CLAHE: `clipLimit=2.0`, `tileGridSize=(8, 8)`
- Gamma: nonaktif secara default, nilai `1.0`
- YOLO: model `models/yolo11n.pt`, CPU, `imgsz=640`, confidence `0.25`

## Hasil unit test

Perintah:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Hasil aktual: **14 test lulus**.

Yang diverifikasi mencakup seluruh test M2 dan M3:

- Validasi dan resize M2 tetap lulus.
- Konversi menghasilkan citra BGR `uint8` dengan ukuran tetap.
- Estimasi noise berupa nilai numerik dan reproducible.
- Bilateral Filter aktif di atas threshold.
- Bilateral Filter dilewati di bawah threshold.
- CLAHE dapat dijalankan.
- Gamma LUT dapat dijalankan dan dapat dinonaktifkan.
- Original tidak berubah setelah enhancement.
- Output detection dan kondisi tanpa deteksi tetap lulus.

## Hasil pengujian aplikasi dan inference

Aplikasi Streamlit dijalankan pada `http://127.0.0.1:8504` menggunakan `datasets/images/rusa.jpg`.

Pada pengujian default:

- Estimasi noise: `4.322`.
- Bilateral Filter: aktif karena `4.322 > 2.0`.
- CLAHE: aktif.
- Gamma: nonaktif.
- Original: 1 objek, label `horse`, confidence `0.451724`, box `[255.48, 116.74, 349.44, 238.57]`.
- Enhanced: 1 objek, label `sheep`, confidence `0.629645`, box `[255.15, 116.99, 349.44, 236.29]`.
- Model dan parameter detection sama untuk kedua citra.

Runner aktual mencatat:

- Model load: `8611.869 ms`.
- Enhancement: `387.017 ms`.
- Inference Original: `8725.605 ms`.
- Inference Enhanced: `904.695 ms`.

Artefak:

- `outputs/detection/rusa_m3_original.jpg`
- `outputs/detection/rusa_m3_enhanced.jpg`
- `outputs/detection/rusa_m3_comparison.json`

Perubahan label/confidence tersebut adalah keluaran aktual model. M3 tidak menyimpulkan bahwa enhancement meningkatkan akurasi; evaluasi berlabel tetap menjadi pekerjaan M4.

## Kendala dan belum dikerjakan

- Inference CPU cukup lambat pada hardware target.
- Model pretrained COCO dapat menghasilkan label yang tidak sesuai spesies sebenarnya; hasil tidak dikoreksi manual.
- Belum ada metrik IoU, precision, recall, mAP, atau ablation V0–V4.
- Belum ada fine-tuning atau dataset evaluasi berlabel.
- Dashboard final dan download result belum dibuat.

## Status M3

- [x] Modul LAB enhancement terpisah.
- [x] Estimasi noise terdokumentasi.
- [x] Bilateral Filter kondisional.
- [x] CLAHE kanal L.
- [x] Gamma Correction LUT opsional.
- [x] Original dipertahankan.
- [x] Original dan Enhanced dideteksi dengan konfigurasi YOLO identik.
- [x] Kontrol enhancement tersedia di Streamlit.
- [x] Unit test M2 dan M3 lulus.
- [x] Pengujian aplikasi aktual berhasil.
- [ ] Evaluasi akurasi enhancement — ditunda ke M4.

M3 layak dinyatakan selesai dalam scope enhancement dan integrasi deteksi. Pengembangan berhenti di M3 dan tidak melanjutkan ke M4 tanpa persetujuan.


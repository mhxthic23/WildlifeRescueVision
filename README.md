# Wildlife Rescue Vision

**Wildlife Rescue Vision** adalah proyek penelitian *computer vision* untuk mendeteksi satwa liar Indonesia berbasis **YOLO11n**, **OpenCV**, **NumPy**, dan **Streamlit**. Penelitian ini mengevaluasi apakah penerapan *image enhancement* (Bilateral Filter kondisional + CLAHE pada kanal luminansi LAB) meningkatkan performa deteksi satwa liar dibandingkan citra **Original**.

---

## Ringkasan Penelitian & Hasil Utama

- **Dataset**: 7.616 gambar unik (44 kelas satwa liar Indonesia) dari gabungan 3 dataset Roboflow setelah deduplikasi SHA-256 (`5.331` train, `1.143` valid, `1.142` test).
- **Model**: YOLO11n *fine-tuned* (`models/best.pt`, 44 kelas; best validation epoch 47 dengan `mAP@50 = 0.8752`), dibandingkan dengan baseline `models/yolo11n.pt` (COCO 80 kelas) pada UI Streamlit.
- **Image Enhancement (M3)**: Modifikasi kanal luminansi `L` (CIE LAB) menggunakan Bilateral Filter kondisional (`noise_threshold=2.0`), CLAHE (`clipLimit=2.0`, `8x8`), serta Gamma Correction opsional (nonaktif pada evaluasi default).
- **Hasil Evaluasi Full Test (1.142 gambar, M5.2)**:

| Metric | Original | Enhanced | Delta (Enhanced − Original) |
|---|---:|---:|---:|
| **Precision** | 0.803744 | 0.734965 | −0.068779 |
| **Recall** | 0.807582 | 0.747564 | −0.060018 |
| **mAP@50** | 0.791872 | 0.730089 | −0.061783 |
| **mAP@50-95** | 0.634142 | 0.572641 | −0.061501 |
| **Inference Time** | 3.5806 ms | 3.5249 ms | −0.0557 ms |

> **Kesimpulan Utama**: Konfigurasi enhancement default yang diuji dalam penelitian ini menurunkan seluruh metrik akurasi deteksi utama pada dataset uji dibandingkan citra Original.

---

## Struktur Repositori

```text
WildlifeRescueVision/
├── app.py                  # Aplikasi Streamlit dual-model (best.pt & yolo11n.pt)
├── config.py               # Konfigurasi path model, inference, dan parameter M3
├── requirements.txt        # Daftar dependency Python 3.13.14
├── src/
│   ├── preprocessing.py    # Validasi gambar & resize proporsional (M2)
│   ├── enhancement.py      # Pipeline LAB enhancement (M3)
│   └── detection.py        # Pipeline inferensi YOLO CPU (M2)
├── scripts/                # Script audit, preparasi dataset, smoke test, dan evaluasi M5.2
├── notebooks/              # Notebook training Google Colab (M4.3)
├── models/                 # best.pt (44 kelas) & yolo11n.pt (baseline COCO)
├── datasets/               # raw/ (read-only) & processed/ (7.616 gambar)
├── outputs/                # Hasil audit, deteksi, & evaluasi M5 (outputs/evaluation/M5/)
├── tests/                  # 14 unit tests (preprocessing, enhancement, detection)
└── docs/                   # Dokumentasi SDLC M1–M6 & laporan hasil penelitian
```

---

## Environment & Instalasi

- Python **3.13.14**, 64-bit (Windows 11)
- Target hardware lokal: Intel Celeron N4020, RAM 4 GB (CPU-only inference); training & full evaluation menggunakan Google Colab GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

---

## Cara Menjalankan Aplikasi & Pengujian

- **Menjalankan aplikasi Streamlit**:
  ```powershell
  streamlit run app.py
  ```
- **Alur UI (3 layar)**:
  1. **Masukkan gambar** — pilih metode masukan (`Unggah Gambar` via `st.file_uploader`, atau `Kamera / Webcam` via `st.camera_input`), pratinjau, lalu klik `"Proses gambar"`.
  2. **Enhancement (tahap demi tahap)** — Bilateral Filter (selalu aktif) $\rightarrow$ CLAHE (opsional, default OFF) $\rightarrow$ Gamma Correction (opsional, default OFF) $\rightarrow$ Tinjauan akhir, lalu klik `"Lanjutkan ke Deteksi"` atau `"Kembali ke Upload"`.
  3. **Hasil Deteksi** — perbandingan deteksi Original vs Enhanced dengan tabel perbandingan, detail deteksi, tombol `"Unduh hasil"` (ZIP + JSON) dan `"Proses gambar lain"` (reset).
- **Menjalankan unit test**:
  ```powershell
  python -m unittest discover tests -v
  ```
- **Menjalankan smoke test evaluasi komparatif (3 gambar, CPU)**:
  ```powershell
  python scripts/evaluate_m52.py --smoke-test
  ```
- **Full evaluation (1.142 gambar, Google Colab GPU)**: lihat [docs/M5_2_Colab_Evaluation_Guide.md](docs/M5_2_Colab_Evaluation_Guide.md).

## Deployment Streamlit Community Cloud

Gunakan `app.py` sebagai entry point dan pilih branch `main` saat membuat aplikasi di Streamlit Community Cloud. Dependensi CPU-only tercantum di [requirements.txt](requirements.txt); model runtime dan pengecualian file upload dijelaskan di [docs/DEPLOYMENT_READINESS.md](docs/DEPLOYMENT_READINESS.md).

---

## Batasan Penelitian

- Dataset memiliki *class imbalance* dan 6 kelas tidak memiliki sampel pada split `test`.
- Test set tidak terverifikasi mewakili kondisi kabut asap karhutla secara merata.
- Evaluasi hanya menggunakan satu arsitektur (YOLO11n) yang dilatih pada citra Original tanpa pelatihan ulang pada citra *enhanced*.
- Artefak lengkap hasil Colab M5.2, M5.3, dan M5.4 telah disinkronkan ke direktori lokal [`outputs/evaluation/M5/`](outputs/evaluation/M5/).

---

## Referensi Dokumentasi (M5 & M6)

- [Ringkasan Evaluasi M5](docs/M5_Evaluation_Summary.md) ([M5.2](docs/M5_2_Full_Evaluation_Report.md) · [M5.3](docs/M5_3_Per_Class_Analysis_Report.md) · [M5.4](docs/M5_4_Visual_Analysis_Report.md))
- [Audit Artefak Penelitian](docs/M6_Research_Artifact_Audit.md)
- [Hasil Penelitian Terkonsolidasi](docs/M6_Research_Results.md) & [Data CSV](docs/M6_Research_Results.csv)
- [Metodologi & Reproduksibilitas](docs/M6_Methodology_and_Reproducibility.md)
- [Pembahasan, Keterbatasan & Kesimpulan](docs/M6_Discussion_and_Conclusion.md)
- [Dokumentasi Final Proyek](docs/M6_Final_Project_Documentation.md)

# M5.4 — Visual Analysis Report (Qualitative Support)

Dokumen ini mencatat hasil analisis visual kualitatif pada **12 sampel gambar test** dari artefak `outputs/evaluation/M5/M5_4_Visual_Analysis/` (`visual_analysis.csv` dan `sample_01.jpg` s.d. `sample_12.jpg`).

---

## 1. Ringkasan 12 Sampel Visual

Sumber: `outputs/evaluation/M5/M5_4_Visual_Analysis/visual_analysis.csv`.

| No | Filename | GT | Orig Det | Enh Det | Orig Conf | Enh Conf | Conf Delta |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `OrangUtan_v2i_yolov11_f68da6283002f2be.jpg` | 1 | 1 | 1 | 0.812340 | 0.258580 | −0.553760 |
| 2 | `Endangered_Animals_In_Indonesia_v1i_yolov11_ea31e48279e68ceb.jpg` | 1 | 1 | 1 | 0.781986 | 0.628441 | −0.153545 |
| 3 | `species_detection_v3i_yolov11_e5d41461ff53092d.jpg` | 2 | 2 | 2 | 0.841588 | 0.850722 | +0.009133 |
| 4 | `species_detection_v3i_yolov11_e3391931c2d2b0d3.jpg` | 1 | 1 | 1 | 0.964440 | 0.965283 | +0.000844 |
| 5 | `species_detection_v3i_yolov11_e0ec9fd6977d0725.jpg` | 1 | 1 | 1 | 0.869191 | 0.865100 | −0.004091 |
| 6 | `species_detection_v3i_yolov11_da437f9eb4f18f9d.jpg` | 1 | 1 | 1 | 0.936990 | 0.953298 | +0.016308 |
| 7 | `OrangUtan_v2i_yolov11_f251f4ef8206db37.jpg` | 1 | 1 | 1 | 0.870176 | 0.843011 | −0.027165 |
| 8 | `species_detection_v3i_yolov11_fe88b0a9d9cfb5f6.jpg` | 1 | 1 | 1 | 0.967068 | 0.959006 | −0.008063 |
| 9 | `OrangUtan_v2i_yolov11_e95ece1ea548a979.jpg` | 1 | 1 | 1 | 0.430517 | 0.614137 | +0.183621 |
| 10 | `species_detection_v3i_yolov11_f37b1dcba058ca3f.jpg` | 1 | 1 | 1 | 0.922692 | 0.936264 | +0.013572 |
| 11 | `Endangered_Animals_In_Indonesia_v1i_yolov11_ee19975298264c28.jpg` | 1 | 1 | 1 | 0.851134 | 0.880993 | +0.029859 |
| 12 | `Endangered_Animals_In_Indonesia_v1i_yolov11_ec57dcc2d8c68736.jpg` | 1 | 1 | 1 | 0.849796 | 0.863868 | +0.014072 |

---

## 2. Observasi Utama
- **Jumlah Deteksi**: Seluruh 12 sampel memiliki jumlah kotak deteksi yang sama antara Original dan Enhanced (dan sesuai dengan jumlah ground truth).
- **Perubahan Confidence**:
  - **7 sampel meningkat** (peningkatan terbesar: `OrangUtan_v2i_yolov11_e95ece1ea548a979.jpg`, dari `0.430517` menjadi `0.614137`, delta `+0.183621`).
  - **5 sampel menurun** (penurunan terbesar: `OrangUtan_v2i_yolov11_f68da6283002f2be.jpg`, dari `0.812340` menjadi `0.258580`, delta `−0.553760`).

---

## 3. Keterbatasan Rekonstruksi & Status Penggunaan

> [!WARNING]
> **Keterbatasan Reproduksibilitas M5.4**:
> - Analisis visual M5.4 menggunakan rekonstruksi pipeline enhancement pada runtime terpisah di Google Colab.
> - Source notebook/script M5.4 tidak tersedia di paket sinkronisasi lokal sehingga kesetaraan implementasinya dengan `src/enhancement.py` yang digunakan di M5.2 **belum dapat diverifikasi**.
> - Oleh karena itu, hasil M5.4 **hanya digunakan sebagai ilustrasi kualitatif** dan tidak boleh menggantikan hasil kuantitatif M5.2.

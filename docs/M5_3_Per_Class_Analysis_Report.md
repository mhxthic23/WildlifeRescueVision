# M5.3 — Per-Class Analysis Report

Dokumen ini merangkum analisis performa per kelas (**Original vs Enhanced**) berdasarkan file CSV aktual: `outputs/evaluation/M5/M5_3_Per_Class_Analysis/per_class_comparison.csv` dan `M5_3_Per_Class_Report.md`.

---

## 1. Ringkasan Distribusi Kelas pada Test Set

- **Total kelas model**: `44`
- **Total ground truth instances**: `1.307` (pada `1.142` gambar test)
- **Kelas aktif dengan sampel uji (`Ground_Truth > 0`)**: `38 kelas`
  - **Meningkat (`mAP50_Delta > 0`)**: `6 kelas`
  - **Tetap (`mAP50_Delta == 0`)**: `11 kelas`
  - **Menurun (`mAP50_Delta < 0`)**: `21 kelas`
- **Kelas tanpa sampel uji (`Ground_Truth == 0`)**: `6 kelas` (`bay cat`, `banded linsang`, `roughneck monitor lizard`, `otter civet`, `pangolin`, `yellow-throated marten`) — metrik bernilai `NaN` dan **tidak** diperlakukan sebagai performa nol.

---

## 2. Kelas dengan Peningkatan mAP@50

| Class_ID | Kelas | GT | mAP@50 Original | mAP@50 Enhanced | Delta mAP@50 | mAP@50-95 Delta |
|---:|---|---:|---:|---:|---:|---:|
| 38 | `squirrel sp` | 6 | 0.0000 | 0.1683 | +0.1683 | +0.0842 |
| 15 | `leopard cat` | 17 | 0.9406 | 0.9708 | +0.0303 | −0.0118 |
| 30 | `pig-tailed macaque` | 126 | 0.9310 | 0.9395 | +0.0086 | +0.0025 |
| 11 | `human` | 40 | 0.9873 | 0.9908 | +0.0036 | +0.0084 |
| 22 | `mongoose sp` | 30 | 0.9239 | 0.9252 | +0.0013 | −0.0076 |
| 32 | `proboscis monkey` | 59 | 0.9596 | 0.9604 | +0.0008 | −0.0133 |

---

## 3. Kelas dengan Penurunan mAP@50 Terbesar (Top 10)

| Class_ID | Kelas | GT | mAP@50 Original | mAP@50 Enhanced | Delta mAP@50 | mAP@50-95 Delta |
|---:|---|---:|---:|---:|---:|---:|
| 37 | `small-toothed palm civet` | 1 | 1.0000 | 0.0000 | −1.0000 | −1.0000 |
| 24 | `mouse sp` | 7 | 0.4594 | 0.0000 | −0.4594 | −0.1364 |
| 21 | `masked palm civet` | 3 | 1.0000 | 0.6634 | −0.3366 | −0.2630 |
| 14 | `komodo` | 47 | 0.9218 | 0.7689 | −0.1528 | −0.1239 |
| 23 | `monitor lizard` | 4 | 1.0000 | 0.9175 | −0.0825 | −0.2386 |
| 41 | `treeshrew sp` | 18 | 0.7267 | 0.6484 | −0.0783 | −0.0790 |
| 33 | `rat` | 12 | 0.5997 | 0.5239 | −0.0758 | −0.0941 |
| 39 | `sun bear` | 71 | 0.9699 | 0.9107 | −0.0591 | −0.0595 |
| 27 | `orangutan` | 34 | 0.8317 | 0.7773 | −0.0544 | +0.0028 |
| 35 | `roulroul` | 20 | 0.9406 | 0.9010 | −0.0396 | −0.0399 |

---

## 4. Kelas dengan mAP@50 Tetap (`Delta = 0.0000`)

11 kelas memiliki `mAP50_Delta == 0.0`:
- Performa sempurna (`1.0000` $\rightarrow$ `1.0000`): `asian elephant` (GT=24), `javan leopard` (GT=26), `bulwer-s pheasant` (GT=18), `hornbill` (GT=17).
- Performa tinggi stabil: `malayan tapir` (GT=22, `0.9505`), `jalak bali` (GT=44, `0.8416`).
- Sampel kecil stabil: `binturong` (GT=2, `0.5050`), `white fronted langur` (GT=2, `0.5050`).
- Tidak terdeteksi di kedua kondisi (`0.0000` $\rightarrow$ `0.0000`): `bird sp` (GT=1), `long-tailed porcupine` (GT=1), `pigeon sp` (GT=1).

---

## 5. Catatan Metodologis
- Kelas dengan jumlah instance kecil ($\text{GT} \le 7$, seperti `small-toothed palm civet` GT=1, `mouse sp` GT=7, `squirrel sp` GT=6, `masked palm civet` GT=3) sangat sensitif terhadap perubahan satu prediksi, sehingga perubahan ekstremnya tidak dapat digeneralisasikan secara statistik.
- Source code Colab M5.3 tidak disertakan dalam paket sinkronisasi `M5_Project_Sync/`, sehingga script lokal M5.3 tidak dibuat ulang agar tidak mengklaim kesetaraan implementasi yang tidak terverifikasi.

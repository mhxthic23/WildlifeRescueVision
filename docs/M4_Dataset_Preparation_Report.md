# M4.2 — Dataset Preparation Report

Tanggal eksekusi: 16 November 2026.

## Status

Dataset gabungan berhasil dibuat di `datasets/processed/` dari 3 dataset mentah di `datasets/raw/`. Folder `datasets/raw/` tetap berstatus read-only dan tidak diubah. SHA-256 dibaca langsung dari artefak audit M4.1 (`outputs/dataset_audit/dataset_audit.json`) tanpa re-hashing redundant.

## Pemetaan Kelas (Normalisasi)

- `Proboscis Monkey` (Endangered Animals) + `Bekantan` (OrangUtan) → `proboscis monkey`
- `Sun Bear` (Endangered Animals) + `sun bear` (Species Detection) → `sun bear`
- Kelas monitor lizard ambigu dipertahankan terpisah: `monitor lizard` vs `roughneck monitor lizard`.
- Kelas kijang/kancil dipertahankan terpisah: `mousedeer` vs `muntjac`.
- Kelas burung/unggas dipertahankan terpisah: `hornbill`, `jalak bali`, `roulroul`, `bulwer-s pheasant`, `great argus pheasant`, `bird sp`, `pigeon sp`.
- Total kelas unik setelah normalisasi: **44 kelas**.

## Hasil Pemrosesan

- **Total gambar mentah**: 8761
- **Kelompok duplikasi SHA-256 dieliminasi**: 605 kelompok (1145 duplikat dibuang)
- **Gambar unik final**: **7616 gambar**
- **Split deterministik 70:15:15**:
  - `train`: 5331 gambar (70.0%)
  - `valid`: 1143 gambar (15.0%)
  - `test`: 1142 gambar (15.0%)

## Distribusi Per Kelas

Daftar 44 kelas:
[
  "anoa",
  "asian elephant",
  "banded civet",
  "banded linsang",
  "bay cat",
  "bearded pig",
  "binturong",
  "bird sp",
  "bulwer-s pheasant",
  "great argus pheasant",
  "hornbill",
  "human",
  "jalak bali",
  "javan leopard",
  "komodo",
  "leopard cat",
  "long-tailed macaque",
  "long-tailed porcupine",
  "malayan civet",
  "malayan porcupine",
  "malayan tapir",
  "masked palm civet",
  "mongoose sp",
  "monitor lizard",
  "mouse sp",
  "mousedeer",
  "muntjac",
  "orangutan",
  "otter civet",
  "pangolin",
  "pig-tailed macaque",
  "pigeon sp",
  "proboscis monkey",
  "rat",
  "roughneck monitor lizard",
  "roulroul",
  "sambar deer",
  "small-toothed palm civet",
  "squirrel sp",
  "sun bear",
  "thick-spined porcupine",
  "treeshrew sp",
  "white fronted langur",
  "yellow-throated marten"
]

## Pencegahan Data Leakage & Validasi

1. **Deduplikasi SHA-256 Pra-Split**: Seluruh kelompok SHA-256 identik telah dipadatkan menjadi tepat 1 representatif sebelum pembagian split, menjamin 0% duplikasi identik lintas train/valid/test.
2. **Kesesuaian Pasangan Gambar-Label**: Seluruh 7616 gambar memiliki label pasangan 1:1 tanpa orphan image atau orphan label.
3. **Validasi Bounding Box**: Total 8.718 bounding boxes terverifikasi. Semua baris koordinat `(x, y, w, h)` berada pada interval `[0, 1]` dengan lebar dan tinggi positif.
4. **Validasi ID Kelas**: Seluruh label telah dimetakan ulang ke indeks `0` sampai `43` (44 kelas aktif).
5. **Background Images**: Terdapat 7 file label kosong (0 bounding box) yang berasal dari dataset mentah `species detection`. File ini dipertahankan di split `train` sebagai background/negative samples resmi YOLO untuk menekan false positive.
6. **Validasi Otomatis**: Diverifikasi 100% lulus oleh `scripts/validate_dataset_m42.py`.

## Artefak M4.2

1. Folder dataset terstruktur:
   - `datasets/processed/train/images` & `labels` (5.331 pasang)
   - `datasets/processed/valid/images` & `labels` (1.143 pasang)
   - `datasets/processed/test/images` & `labels` (1.142 pasang)
2. Konfigurasi YOLO: `datasets/processed/data.yaml`
3. Manifest ketertelusuran: `datasets/processed/dataset_manifest.csv`
4. Script validasi: `scripts/validate_dataset_m42.py`
5. Laporan: `docs/M4_Dataset_Preparation_Report.md`

**Status: M4.2 Selesai.**

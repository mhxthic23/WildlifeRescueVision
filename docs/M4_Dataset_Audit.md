# M4.1 — Audit Dataset Satwa Liar Indonesia

Tanggal audit: 16 November 2026. Audit dilakukan read-only pada `datasets/raw/`.

## 1. Ringkasan dan struktur aktual

Dataset ditemukan melalui folder yang memiliki `data.yaml`:

- `Endangered Animals In Indonesia.v1i.yolov11`: 6 kelas, 1.983 gambar.
- `OrangUtan.v2i.yolov11`: 5 kelas, 995 gambar.
- `species detection.v3i.yolov11`: 35 kelas, 5.783 gambar.

Total: 46 ID kelas mentah dan 8.761 gambar. Semua split yang tersedia berisi JPG; tidak ditemukan JPEG, PNG, atau WEBP.

| Dataset | train | valid | test | Catatan |
|---|---:|---:|---:|---|
| Endangered | 1.748 | 151 | 84 | Struktur split lengkap |
| OrangUtan | 735 | 260 | 0 | Folder `test` tidak ada |
| Species Detection | 4.442 | 0 | 1.341 | Folder `valid` tidak ada, walau dirujuk `data.yaml` |

Ketiganya memiliki `data.yaml`, `train/images`, dan `train/labels`. Inventaris terperinci ada di [dataset_audit.json](../outputs/dataset_audit/dataset_audit.json) dan [split_statistics.csv](../outputs/dataset_audit/split_statistics.csv).

## 2. Pasangan gambar-label

Semua gambar pada split yang ada memiliki tepat satu file label pasangan. Tidak ditemukan gambar tanpa label atau label tanpa gambar:

| Dataset | Gambar | Label | Berpasangan | Tanpa label | Orphan |
|---|---:|---:|---:|---:|---:|
| Endangered | 1.983 | 1.983 | 1.983 | 0 | 0 |
| OrangUtan | 995 | 995 | 995 | 0 | 0 |
| Species Detection | 5.783 | 5.783 | 5.783 | 0 | 0 |

## 3. Kelas dan statistik anotasi

Daftar lengkap ID, nama kelas, dan jumlah anotasi per split tersedia di [class_statistics.csv](../outputs/dataset_audit/class_statistics.csv).

**Endangered Animals In Indonesia:** `0 Asian Elephant`, `1 Hornbill`, `2 Javan Leopard`, `3 Malayan Tapir`, `4 Proboscis Monkey`, `5 Sun Bear`.

**OrangUtan – IoT Wild:** `0 Anoa`, `1 Bekantan`, `2 Jalak Bali`, `3 Komodo`, `4 Orangutan`.

**Species Detection:** `0 banded civet`, `1 banded linsang`, `2 bay cat`, `3 bearded pig`, `4 binturong`, `5 bird sp`, `6 bulwer-s pheasant`, `7 great argus pheasant`, `8 human`, `9 leopard cat`, `10 long-tailed macaque`, `11 long-tailed porcupine`, `12 malayan civet`, `13 malayan porcupine`, `14 masked palm civet`, `15 mongoose sp`, `16 monitor lizard`, `17 mouse sp`, `18 mousedeer`, `19 muntjac`, `20 otter civet`, `21 pangolin`, `22 pig-tailed macaque`, `23 pigeon sp`, `24 rat`, `25 roughneck monitor lizard`, `26 roulroul`, `27 sambar deer`, `28 small-toothed palm civet`, `29 squirrel sp`, `30 sun bear`, `31 thick-spined porcupine`, `32 treeshrew sp`, `33 white fronted langur`, `34 yellow-throated marten`.

Audit anotasi menemukan nol masalah pada seluruh split: semua baris YOLO memiliki lima kolom valid, ID berada dalam daftar kelas, koordinat berada pada rentang 0–1, lebar/tinggi positif, dan tidak ada file label kosong.

## 4. Kandidat normalisasi

Rekomendasi ini tidak mengubah file asli:

| Kandidat | Keputusan awal |
|---|---|
| `Sun Bear` / `sun bear` | Kandidat kuat menjadi `sun bear`, setelah konfirmasi kebijakan kelas. |
| `Proboscis Monkey` / `Bekantan` | Sinonim umum; kandidat menjadi `proboscis monkey`, setelah konfirmasi semantik. |
| `monitor lizard` / `roughneck monitor lizard` | Jangan digabung otomatis; kelas kedua lebih spesifik. |
| `mousedeer` / `muntjac` | Jangan digabung tanpa keputusan taksonomi. |

`Hornbill`, `Jalak Bali`, `roulroul`, dan pheasant/bird tidak disamakan otomatis. Kelas civet dan macaque yang berbeda juga dipertahankan terpisah.

## 5. Duplikasi dan data leakage

SHA-256 dijalankan pada seluruh 8.761 gambar. Ditemukan **605 kelompok gambar identik**. Tidak ditemukan kelompok SHA-256 lintas tiga dataset. Duplikasi internal tetap dapat menyebabkan leakage jika satu kelompok ditempatkan pada split berbeda saat penggabungan.

Perceptual hash dijalankan pada sampel deterministik 200 gambar per dataset (600 gambar) dan menghasilkan 110 kelompok kandidat kemiripan. Hasil ini bukan bukti duplikasi final dan perlu pemeriksaan manual. Detail ada di [duplicate_groups.json](../outputs/dataset_audit/duplicate_groups.json).

## 6. Lisensi dan sumber

Ketiga README menyatakan **CC BY 4.0** dan mencantumkan sumber Roboflow:

- Endangered Animals In Indonesia: <https://universe.roboflow.com/cib-ai/endangered-animals-in-indonesia-hchek/dataset/1>
- OrangUtan – IoT Wild: <https://universe.roboflow.com/iot-wild/orangutan/dataset/2>
- Species Detection: <https://universe.roboflow.com/species-detection-dwvhy/species-detection-oyiab/dataset/3>

README menyebut dataset disediakan oleh pengguna Roboflow. Detail atribusi tambahan tidak ditemukan dalam metadata lokal; kewajiban atribusi final perlu diverifikasi sebelum distribusi.

## 7. Kesiapan dan keputusan yang diperlukan

Dataset **belum layak langsung digabung**. Anotasi dan pasangan file bersih, tetapi split tidak seragam, ada 605 kelompok duplikasi identik, dan terdapat kandidat sinonim/kelas spesifik yang belum diputuskan.

Sebelum M4.2, perlu diputuskan: pemulihan atau pengadaan split `valid` Species dan `test` OrangUtan; aturan deduplikasi dan split final; normalisasi `Proboscis Monkey`–`Bekantan` serta `Sun Bear`–`sun bear`; kebijakan kelas umum/spesifik; dan verifikasi atribusi CC BY 4.0.

## 8. Artefak dan batasan

Audit dijalankan oleh [audit_datasets.py](../scripts/audit_datasets.py), yang hanya menulis artefak di [outputs/dataset_audit/](../outputs/dataset_audit/). Dataset mentah, anotasi, dan `data.yaml` tidak diubah. Perceptual hash hanya sampel, bukan pemeriksaan exhaustif.

**Status: M4.1 selesai; M4.2 belum dimulai.**

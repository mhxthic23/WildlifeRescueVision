# M6.4 — Discussion, Limitations & Conclusion

---

## A. Main Findings

Pada evaluasi komparatif terhadap **1.142 gambar test** menggunakan model **YOLO11n (`best.pt`)** dengan parameter inferensi identik (`imgsz=640`, `conf=0.25`), citra **Original** memperoleh performa lebih tinggi dibandingkan citra **Enhanced** pada seluruh metrik akurasi deteksi utama:

- **Precision**: `0.803744` (Original) vs `0.734965` (Enhanced) — turun `0.068779`.
- **Recall**: `0.807582` (Original) vs `0.747564` (Enhanced) — turun `0.060018`.
- **mAP@50**: `0.791872` (Original) vs `0.730089` (Enhanced) — turun `0.061783`.
- **mAP@50-95**: `0.634142` (Original) vs `0.572641` (Enhanced) — turun `0.061501`.

Hasil ini menunjukkan bahwa penerapan pipeline *image enhancement* default M3 (Bilateral Filter kondisional + CLAHE) sebelum inferensi tidak meningkatkan akurasi deteksi secara agregat pada dataset uji ini.

---

## B. Possible Explanations

Beberapa hipotesis ilmiah yang mungkin menjelaskan penurunan performa pada kondisi Enhanced:

1. **Hilangnya Detail Tekstur Halus oleh Bilateral Filtering**:
   Bilateral filter diterapkan secara otomatis ketika estimasi noise melebihi ambang `2.0`. Pada citra satwa liar yang berukuran kecil, jauh dari kamera, atau berkamuflase (seperti burung, reptil, atau mamalia kecil), penghalusan tepi berpotensi mengaburkan pola bulu/kulit yang penting bagi fitur deteksi YOLO11n.
2. **Penguatan Noise dan Artefak Latar oleh CLAHE**:
   CLAHE (`clipLimit=2.0`, `8x8` grid) meningkatkan kontras lokal secara seragam di seluruh tile gambar. Pada citra kamera jebak (*camera trap*) atau foto beresolusi terbatas yang tidak mengalami kabut berat, peningkatan kontras lokal dapat memperkuat tekstur latar belakang (dedaunan, bayangan, atau noise sensor) sehingga memicu *false positive*—sejalan dengan penurunan Precision yang lebih besar (`−0.068779`) dibandingkan Recall (`−0.060018`).
3. **Distribution Shift antara Data Training dan Data Uji**:
   Model `best.pt` dilatih dan diseleksi secara eksklusif menggunakan citra **Original** (`datasets/processed/train` dan `valid`). Ketika citra uji diubah distribusinya melalui transformasi luminansi non-linear (CLAHE + smoothing), fitur statistik input saat inferensi bergeser dari distribusi yang dipelajari oleh bobot konvolusi model.
4. **Ketidaksesuaian Enhancement Umum terhadap Keragaman Spesies**:
   Satu konfigurasi parameter enhancement statis (`noise_threshold=2.0`, `clipLimit=2.0`) belum tentu optimal untuk 44 spesies berbeda dengan kondisi pencahayaan, ukuran objek, dan latar habitat yang heterogen. Dampak enhancement bersifat spesifik per kelas dan per kondisi citra.

*(Catatan: Penjelasan di atas merupakan hipotesis interpretatif berdasarkan karakteristik algoritma dan perilaku metrik, bukan bukti kausal eksperimental terpisah.)*

---

## C. Per-Class Analysis

Temuan M5.3 menunjukkan bahwa dampak enhancement bervariasi antar kelas (ada kelas yang meningkat, menurun, dan tetap). Dalam menginterpretasikan variasi per kelas tersebut, beberapa faktor kritis harus diperhatikan:

- **Ketidakseimbangan Kelas (*Class Imbalance*)**: Dataset memiliki kesenjangan jumlah sampel yang tajam antara kelas dominan (misalnya `great argus pheasant`, `pig-tailed macaque`, `bearded pig`) dan kelas langka (*tail classes*).
- **Sensitivitas Sampel Kecil**: Pada kelas dengan hanya beberapa instance di split `test`, perubahan deteksi pada 1 atau 2 gambar saja dapat menyebabkan lonjakan atau kejatuhan mAP@50 yang sangat ekstrem. Oleh karena itu, peningkatan atau penurunan drastis pada kelas berjumlah sampel kecil tidak dapat dijadikan kesimpulan yang stabil secara statistik.
- **Kelas Tanpa Sampel Uji**: Terdapat 6 kelas yang memiliki 0 bounding box pada split `test` (`banded linsang`, `bay cat`, `otter civet`, `pangolin`, `roughneck monitor lizard`, `yellow-throated marten`). Metrik `NaN` pada kelas-kelas ini menunjukkan ketiadaan data uji, bukan performa deteksi nol.

---

## D. Visual Analysis

Pada 12 sampel visual M5.4, jumlah kotak deteksi (*bounding box*) antara Original dan Enhanced tercatat sama pada seluruh sampel, dengan **7 sampel mengalami peningkatan confidence** (terbesar `0.430517 → 0.614137`) dan **5 sampel mengalami penurunan confidence** (terbesar `0.812340 → 0.258580`).

Temuan ini memperlihatkan secara kualitatif bahwa enhancement dapat membantu memperjelas objek pada sebagian kasus visual tertentu, namun sekaligus dapat melemahkan keyakinan model secara drastis pada kasus lain. Meskipun demikian, hasil M5.4 hanya berfungsi sebagai ilustrasi kualitatif karena hanya mencakup 12 sampel dan menggunakan rekonstruksi pipeline enhancement pada runtime baru yang belum terverifikasi identik dengan `src/enhancement.py` pada M5.2.

---

## E. Limitations

Batasan penelitian berikut harus disampaikan secara transparan dalam laporan akademik/jurnal:

1. **Keterbatasan Cakupan Dataset**: Dataset hanya berasal dari 3 kumpulan data publik Roboflow dengan ketidakseimbangan kelas yang tinggi dan 6 kelas tidak terwakili di split `test`.
2. **Representasi Kondisi Visual Karhutla**: Test set tidak terverifikasi mewakili kondisi kabut asap kebakaran hutan (*karhutla*) secara menyeluruh; sebagian besar gambar merupakan citra normal tanpa kabut berat atau kondisi *low-light* ekstrem.
3. **Keterbatasan Arsitektur Tunggal**: Evaluasi hanya menggunakan satu model deteksi ringan (**YOLO11n**) dan belum mencakup varian model berkapasitas lebih besar atau arsitektur detektor lain.
4. **Konfigurasi Enhancement Terbatas**: Hanya satu konfigurasi parameter default (`EnhancementConfig`) yang dievaluasi pada full test, tanpa eksplorasi tuning adaptif per kondisi citra dan dengan Gamma Correction nonaktif.
5. **Tidak Ada Pelatihan Ulang pada Data Enhanced**: Model `best.pt` hanya dilatih pada citra Original; model tidak pernah dilatih menggunakan dataset *enhanced* maupun campuran *original-enhanced*.
6. **Keterbatasan Analisis Visual & Reproduksibilitas M5.4**: Analisis visual hanya mencakup 12 sampel dengan implementasi enhancement yang belum terverifikasi identik dengan M5.2.
7. **Batas Generalisasi**: Hasil penelitian ini berlaku spesifik untuk kombinasi model, dataset, dan konfigurasi enhancement yang diuji, serta tidak boleh digeneralisasikan sebagai kegagalan metode *image enhancement* secara universal.

---

## F. Future Work

1. **Enhancement Adaptif Khusus Kabut/Asap (*Dehazing*)**: Menguji metode *dehazing* atau *low-light enhancement* yang hanya aktif ketika indikator kabut/kontras rendah terdeteksi secara nyata.
2. **Evaluasi Terstratifikasi Berdasarkan Kondisi Citra**: Memisahkan data uji menjadi subset citra normal, *low-light*, dan *haze/smoke* untuk mengukur dampak enhancement secara spesifik pada kondisi terdegradasi.
3. **Pelatihan dengan Mixed Original–Enhanced Dataset**: Melatih ulang atau melakukan *fine-tuning* YOLO11n menggunakan augmentasi kombinasi citra Original dan Enhanced untuk mengurangi *distribution shift*.
4. **Optimasi Parameter & Perbandingan Metode**: Membandingkan berbagai teknik enhancement (mis. Retinex, Zero-DCE, DCP dehazing) serta menguji dampaknya terhadap ukuran objek kecil vs besar.
5. **Perluasan Model & Dataset**: Menguji varian YOLO11s/m serta menambah data citra satwa liar Indonesia, khususnya untuk kelas langka dan citra berlatar asap/kabut nyata.

---

## G. Conclusion

Berdasarkan evaluasi kuantitatif pada 1.142 gambar uji satwa liar Indonesia, pipeline *image enhancement* (Bilateral Filter kondisional + CLAHE pada kanal luminansi LAB) dengan konfigurasi default yang diuji dalam penelitian ini **belum meningkatkan performa deteksi YOLO11n secara keseluruhan** dibandingkan citra Original (`mAP@50` turun dari `0.791872` menjadi `0.730089` dan `mAP@50-95` turun dari `0.634142` menjadi `0.572641`). Meskipun demikian, variasi hasil per kelas dan peningkatan *confidence* pada sebagian sampel visual menunjukkan bahwa dampak enhancement bersifat kondisional; oleh karena itu, penelitian lanjutan perlu memfokuskan penerapan enhancement adaptif yang terkalibrasi khusus pada citra terdegradasi kabut/pencahayaan rendah serta pelatihan model yang selaras dengan domain citra *enhanced*.

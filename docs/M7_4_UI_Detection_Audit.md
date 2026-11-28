# M7.4 — Audit UI/UX dan Peningkatan Deteksi

Status: audit read-only. Tidak ada source code, model, dataset, atau konfigurasi M1–M6 yang diubah. Audit dilakukan dengan inspeksi seluruh enam mockup, source code dan konfigurasi, serta laporan evaluasi yang telah tersedia. Tidak dilakukan inferensi tambahan atau evaluasi dataset.

## Ringkasan eksekutif

Tema warna, pengaturan sidebar, dan struktur tiga layar yang diminta sebagian besar sudah tampak pada implementasi. Namun, masih ada perbedaan visual dan alur penting dibandingkan mockup. Temuan paling kritis adalah tombol menuju layar hasil hanya mengganti state layar: `app.py` tidak memanggil `detect_image()` di mana pun. Karena hasil deteksi diinisialisasi `None`, layar hasil akan menampilkan pesan bahwa hasil belum tersedia. Dengan demikian, penyebab langsung hasil deteksi yang sedikit belum dapat dinilai dari perilaku inferensi aplikasi yang berjalan; pipeline belum dipanggil dari UI saat ini.

Untuk detector yang nantinya benar-benar dijalankan, kandidat yang masuk akal adalah resolusi efektif, objek kecil/bertumpuk, batas kelas model, karakteristik YOLO11n, dan perubahan citra oleh enhancement. Confidence `0.25` dapat membuang kandidat ber-confidence rendah; `max_det=300` tidak tampak sebagai pembatas praktis kecuali ada lebih dari 300 prediksi. Kandidat tersebut perlu dibedakan melalui pengamatan per gambar, bukan dianggap sebagai akar masalah yang sudah terbukti.

## 1. Analisis mockup

Semua file berikut diperiksa secara visual:

- `assets/reference/01 Upload.png` dan `01 Upload — Sidebar tertutup.png`
- `assets/reference/02 Enhancement.png` dan `02 Enhancement — Sidebar tertutup.png`
- `assets/reference/03 Hasil Deteksi.png` dan `03 Hasil Deteksi — Sidebar tertutup.png`

Kesamaan visual di seluruh layar:

- Latar berupa foto hutan gelap bertekstur; permukaan/sidebar hijau sangat gelap.
- Aksen oranye hangat dipakai untuk tombol utama, ikon, checkbox aktif, slider, serta border upload putus-putus.
- Tipografi sans-serif: judul besar dan tebal, teks utama krem pucat, teks sekunder hijau-keabuan.
- Sidebar tetap di kiri saat terbuka, dengan branding, judul “Pengaturan”, kontrol eksperimen, dan status model/device di kaki sidebar. Mockup sidebar tertutup mempertahankan layout utama tanpa sidebar.
- Kartu memiliki sudut membulat, border hijau tipis, ruang antarkomponen konsisten, dan tidak mendominasi gambar utama.

Urutan serta komponen layar:

1. **Upload** — judul/subjudul; dropzone besar; petunjuk format dan batas resize; tombol pilih file; tiga kartu langkah validasi/enhancement/deteksi; tombol “Proses gambar”.
2. **Enhancement** — pill nama file, dimensi dan status filter; preview Original dan Enhanced berdampingan; lima metrik waktu (Resize, Filter, CLAHE, Gamma, Total); tombol “Jalankan deteksi” dan “Ganti gambar”.
3. **Hasil** — preview Original/Enhanced dengan jumlah objek pada judul masing-masing; tabel ringkas metrik Original, Enhanced, dan Selisih; tombol unduh dan proses gambar lain.

Sidebar referensi menempatkan checkbox filter noise kondisional, CLAHE, dan Gamma serta parameter di luar area utama. Mockup menampilkan nilai contoh, bukan hasil evaluasi atau parameter optimal yang tervalidasi.

## 2. Kondisi UI saat ini

Inspeksi `app.py` dan modul backend menemukan:

- Streamlit `layout="wide"` dengan tiga state layar (`upload`, `analisis`, `hasil`) dan penyimpanan state melalui `st.session_state`.
- CSS memakai warna dasar yang mendekati palet mockup, tetapi `.stApp` hanya memakai warna solid `#071B16`; tekstur foto hutan tidak diterapkan sebagai background.
- Upload menerima satu JPG/JPEG/PNG atau foto dari `st.camera_input`; keduanya melewati `prepare_image()`, yang memvalidasi lalu membatasi sisi terpanjang ke 1280 px.
- Sidebar menyediakan selector model, checkbox Bilateral/CLAHE/Gamma, parameter enhancement dalam expander, confidence, IoU, max detection, image size, dan opsi visualisasi. Default app: Bilateral ON, CLAHE OFF, Gamma OFF; confidence 0.25, IoU 0.45, max_det 300, imgsz 640; device CPU.
- Enhancement dihitung bertahap dalam urutan Original → Bilateral → CLAHE opsional → Gamma opsional. Deteksi yang dirancang di layar hasil membandingkan citra Original dengan hasil enhancement final.
- Tombol “Lanjutkan ke Hasil Deteksi” hanya mengubah state layar. `detect_image()` diimpor tetapi tidak dipanggil di `app.py`. `original_output` dan `enhanced_output` diinisialisasi `None`, sedangkan layar hasil mensyaratkan keduanya sudah terisi. Secara statis, alur hasil berhenti pada pesan “Hasil deteksi belum tersedia”; hasil model tidak dibuat oleh alur UI sekarang.
- Ada radio model wildlife 44 kelas dan baseline COCO 80 kelas. Pilihan wildlife menjadi default; label model/device di kaki sidebar tetap generik (“YOLO nano | CPU only”).
- Aplikasi memiliki tambahan eksperimen snapshot A/B/C/D, detail deteksi, verifikasi manusia, serta riwayat sesi yang tidak terdapat pada mockup.

## 3. Gap terhadap mockup

| Area | Mockup | Kondisi implementasi | Dampak |
|---|---|---|---|
| Background | Tekstur foto hutan gelap | Warna solid, tanpa gambar tekstur | Identitas visual paling mencolok hilang |
| Header utama | Judul/subjudul serta kontrol menu | Tidak ada judul halaman utama yang setara; header Streamlit disembunyikan oleh CSS | Hierarki layar dan kontrol sidebar berpotensi sulit ditemukan |
| Upload | Dropzone, tiga kartu langkah, tombol pilih file dan proses | Dropzone/preview/input tersedia; tiga kartu langkah dan tata letak mockup tidak tampak di renderer upload | Alur kurang terbaca dan berbeda dari acuan |
| Enhancement | Status noise/ambang, lima kartu metrik | Pill konfigurasi hanya merangkum ON/OFF; empat kartu waktu tanpa Resize | Status kondisional dan satu metrik acuan tidak ditampilkan |
| Tombol/alur | “Jalankan deteksi” dari layar enhancement | Tombol bernama “Lanjutkan ke Hasil Deteksi” hanya berpindah layar | Tidak menjalankan inferensi; hasil tidak tersedia |
| Hasil | Jumlah objek di header gambar dan tabel ringkas empat metrik | Kartu jumlah objek, tabel dengan tambahan “Total waktu proses”, detail/history/review | Lebih padat dari acuan; fungsi tambahan menggeser fokus |
| Sidebar | Parameter eksperimen ringkas, branding/status model akurat | Banyak kontrol sudah sesuai; selector model dan visualisasi menambah tinggi; footer model generik | Kontrol mudah memenuhi sidebar; status model aktif kurang informatif |
| Navigasi/sidebar tertutup | Mockup secara eksplisit menunjukkan dua keadaan sidebar | CSS menyembunyikan `header`; perilaku kontrol collapse tidak diverifikasi di browser | Perlu verifikasi agar mode tertutup tetap dapat dicapai |
| Reset | Reset eksperimen yang terlihat dan konsisten | Reset menulis state backing; widget memakai key Streamlit terpisah (mis. `sb_conf`, `sb_iou`, `sb_bilateral`) | Nilai kontrol dapat tidak ikut reset kecuali key widget diselaraskan |

Selain itu, pemuatan upload baru hanya dilakukan jika nama file berubah atau `prepared` kosong. Mengunggah konten berbeda dengan nama yang sama dalam sesi yang sama berpotensi mempertahankan gambar lama.

## 4. Penyebab potensial deteksi kurang

| Kandidat | Bukti aktual | Penilaian audit |
|---|---|---|
| Confidence terlalu tinggi | App memakai `conf=0.25` sebagai nilai state/default dan menyediakan slider 0.05–0.95. Evaluasi M5.2 juga memakai 0.25. | Threshold ini dapat menyaring kandidat lemah, tetapi tidak ada hasil threshold rendah pada gambar bermasalah untuk membuktikan bahwa ini penyebab utama. Uji perubahan harus mencatat false positive sekaligus recall. |
| Resize dan image size | `prepare_image()` mengecilkan gambar besar hingga sisi terpanjang 1280 px. Inference default `imgsz=640`; pilihan UI 640/960/1280. | Objek kecil dapat kehilangan detail saat downscale/letterbox. Pilihan imgsz lebih tinggi hanya dapat menjaga detail yang masih ada; tidak mengembalikan informasi yang hilang pada resize awal. Perlu melihat dimensi dan ukuran objek pada input yang gagal. |
| `max_det` | Default 300; UI memberi 100/300/500/1000; nilai diteruskan ke `model.predict()`. | Tidak mungkin membatasi gambar yang jumlah prediksi validnya di bawah batas ini. Relevan hanya jika hasil kandidat memang menyentuh batas. Tidak ada bukti hit count pada batas. |
| NMS / IoU | Default IoU NMS 0.45; UI 0.1–0.9; nilai diteruskan ke Ultralytics. | NMS dengan IoU lebih rendah cenderung menekan lebih banyak box yang overlap; menaikkan IoU dapat mempertahankan objek bertumpuk, tetapi juga meningkatkan duplikasi. Bukan solusi tanpa inspeksi box dan false positive. |
| Objek kecil/bertumpuk | Tidak ada pengukuran ukuran objek atau contoh kegagalan yang disertakan dalam tugas. | Hipotesis masuk akal untuk scene padat, tetapi tidak terkonfirmasi dari kode saja. |
| Kelas/model tidak sesuai | Default aplikasi `models/best.pt` (YOLO11n fine-tuned, 44 kelas sesuai `datasets/processed/data.yaml`); opsi lain `models/yolo11n.pt` COCO 80 kelas. | Model wildlife tidak bisa mengeluarkan kelas di luar 44 labelnya; baseline COCO bukan model spesialis satwa dan labelnya terbatas pada ontologi COCO. Ketepatan kelas gambar harus cocok dengan model yang dipilih. |
| Kapasitas dan data latih | Dokumentasi menyebut YOLO11n (sekitar 2,6 juta parameter) dilatih pada 5.331 gambar dan 44 kelas; 8.718 box, distribusi kelas tidak merata. Enam kelas tidak memiliki sampel test dan sejumlah kelas sangat jarang. | Keterbatasan varian nano, data langka/imbalance, domain shift, dan contoh latih terbatas mungkin memengaruhi recall. Tidak bisa dipisahkan tanpa bukti per gambar/kelas. |
| Objek saling overlap | NMS tersedia dan ambang IoU dapat diubah, tetapi tidak ada diagnostik yang menunjukkan box mana yang dibuang. | Mungkin terkait suppression NMS atau model gagal memisahkan instance; perlu gambar beranotasi serta hasil kandidat sebelum/sesudah NMS untuk memastikan. |
| Bilateral / CLAHE / Gamma | App default Bilateral ON kondisional, CLAHE OFF, Gamma OFF. `enhance_image()` memproses kanal luminansi LAB; noise threshold 2.0. | Filter dapat mengurangi detail objek kecil; CLAHE/Gamma mengubah luminansi dan skor model. Enhancement bukan jaminan peningkatan deteksi. |
| Bukti evaluasi enhancement | M5.2 pada `best.pt`, `imgsz=640`, `conf=0.25`, 1.142 gambar: Original recall 0.807582, Enhanced 0.747564; mAP50 masing-masing 0.791872 dan 0.730089. Konfigurasi evaluasi mengaktifkan Bilateral kondisional dan CLAHE, Gamma OFF. | Mendukung kehati-hatian terhadap enhancement M3 default secara agregat pada test tersebut, bukan bukti untuk setiap foto atau konfigurasi default UI saat ini (CLAHE OFF). |
| Hasil visual contoh | M5.4 melaporkan jumlah box sama pada 12 sampel, tetapi dokumen sendiri menandai rekonstruksi enhancement belum dapat diverifikasi. | Tidak mewakili scene padat dan bukan dasar untuk menjelaskan kasus ini. |
| Hasil inferensi UI | `detect_image()` tidak dipanggil dalam `app.py`; layar hasil hanya membaca output state. | Ini penyebab langsung tidak adanya hasil deteksi melalui alur UI saat ini. Tidak membuktikan penyebab model hanya mendeteksi sebagian objek pada penggunaan lain. |

## 5. Audit pipeline detection

**Model dan konfigurasi**

- `config.py`: `MODEL_PATH` menunjuk `models/yolo11n.pt`; `WILDLIFE_MODEL_PATH` menunjuk `models/best.pt`; `DEFAULT_MODEL_PATH` adalah checkpoint wildlife; `DEVICE="cpu"`; `IMAGE_SIZE=640`; `CONFIDENCE_THRESHOLD=0.25`; `MAX_IMAGE_SIDE=1280`.
- `app.py`: model wildlife default dan model COCO alternatif dipilih di sidebar. `get_model(model_path)` memanggil `load_model_timed(model_path)`.
- `src/detection.py`: `predict_image()` meneruskan `conf`, `iou`, `max_det`, `imgsz`, dan device ke `model.predict()`. Default fungsi: confidence 0.25, IoU 0.45, max_det 300, imgsz 640. `detect_image()` mengekstrak label, confidence dan koordinat box.
- Perbedaan yang perlu dijaga: default `load_model()` pada `src/detection.py` adalah `MODEL_NAME` (checkpoint COCO), sedangkan aplikasi memilih model eksplisit melalui sidebar. Pemanggil baru sebaiknya tetap menggunakan path aktif secara eksplisit.

**Urutan data yang direncanakan**

`upload/camera → prepare_image (decode + resize maksimum 1280) → enhancement akhir → inferensi Original dan Enhanced → output/visualisasi/tabel`

Bagian preprocess serta enhancement ada dan mempunyai pilihan tahap; penghubung UI ke inferensi belum ada pada source yang diaudit. Pengaturan di sidebar saat ini tidak dapat memengaruhi hasil yang tidak pernah dihitung.

**Batas bukti**

Tidak ada inferensi tambahan, pengujian beberapa threshold, atau evaluasi dataset dalam audit ini. Tidak tersedia hasil pra-NMS, kurva confidence untuk gambar bermasalah, atau contoh input beranotasi. Oleh karena itu, penyebab deteksi parsial selain alur UI yang tidak memanggil model tetap merupakan hipotesis.

## 6. Rekomendasi parameter

Rekomendasi berikut adalah titik awal eksperimen terkontrol untuk milestone implementasi/evaluasi, bukan klaim nilai optimal:

| Parameter | Default yang disarankan | Uji pembanding bila kasus memerlukannya | Catatan |
|---|---:|---|---|
| Confidence | 0.25 untuk baseline yang sebanding dengan M5.2 | 0.10–0.20 untuk orientasi recall | Catat false positive/duplikasi; jangan menyamakan jumlah box dengan akurasi |
| IoU NMS | 0.45 | Bandingkan sekitar 0.35 dan 0.55 untuk scene overlap | Perubahan arah suppression perlu dibaca bersama box yang salah/duplikat |
| `max_det` | 300 | Naikkan hanya bila output menyentuh batas | Hindari menganggap nilai cap sebagai akar masalah tanpa hit count |
| `imgsz` | 640 sebagai baseline | 960, lalu 1280 pada subset terpilih dengan objek kecil | CPU dapat menjadi jauh lebih lambat; resize awal tetap membatasi detail |
| Model | `best.pt` untuk kelas wildlife yang didukung | Baseline COCO hanya sebagai pembanding kelas relevan | Tampilkan model aktif dan daftar/jumlah kelas secara jelas |
| Enhancement | Bilateral ON kondisional; CLAHE OFF; Gamma OFF | Aktifkan satu tahap tiap kali dan bandingkan dengan Original | Sesuai default UI yang diminta; jangan mengasumsikan hasil M5.2 berlaku untuk CLAHE OFF |

Mulai dengan satu gambar padat yang dipilih pengguna, simpan parameter serta output Original/Enhanced, dan inspeksi box/count/confidence. Jangan melakukan evaluasi dataset penuh sebelum ada kebutuhan dan persetujuan terpisah.

## 7. Rencana redesign sesuai mockup

1. Pertahankan palet, proporsi, komponen dan urutan dari enam mockup; tambahkan tekstur hutan yang sama/selaras sebagai background, bukan mengganti referensi dengan konsep visual baru.
2. Pastikan setiap layar memiliki judul/subjudul utama dan tombol collapse sidebar tetap tersedia pada kondisi terbuka/tertutup.
3. Upload: dropzone dan hint yang mudah ditemukan, tiga kartu langkah, preview/dimensi, dan tombol proses hanya aktif setelah file valid.
4. Enhancement: file/dimensi, status filter berbasis noise dan ambang, Original vs final Enhanced, lima metrik yang ada di mockup, serta tombol Jalankan deteksi dan Ganti gambar.
5. Hasil: jumlah objek di tiap panel, dua gambar sejajar, tabel perbandingan ringkas sesuai mockup, unduh dan proses gambar lain. Detail tambahan ditempatkan dalam expander agar tidak memenuhi alur utama.
6. Jaga tampilan responsif dan periksa kedua kondisi sidebar. Hindari memasukkan kontrol eksperimen ke area utama.

## 8. Rencana workflow enhancement

Semua checkbox, slider, nilai parameter, confidence/IoU dan reset berada di sidebar. Checkbox setiap tahap bekerja independen:

`Original → Bilateral (ON default, kondisional pada noise) → CLAHE (OFF default, opsional) → Gamma (OFF default, opsional) → Detection`

- Tahap OFF tidak dijalankan dan input tahap berikutnya menerima hasil tahap aktif terakhir.
- Parameter filter berada di expander sidebar: diameter/sigma/ambang noise untuk Bilateral; clipLimit/tileGrid untuk CLAHE; gamma untuk Gamma.
- Sidebar menampilkan model terpilih, kelas, dan device aktual. Reset mengatur nilai state **dan** key widget Streamlit agar tampilan serta parameter inferensi kembali konsisten.
- Perubahan file, model, parameter enhancement, confidence, IoU, max_det atau imgsz menginvalidasi hasil yang terdampak; hasil lama tidak boleh tampak seolah memakai parameter baru.
- Simpan konfigurasi bersama hasil Original dan Enhanced supaya perbandingan dapat ditafsirkan dan diulang.
- `src/enhancement.py` sudah mendukung tahap independen melalui `EnhancementConfig`; gunakan implementasi itu tanpa membuat jalur pemrosesan kedua.

## 9. File yang perlu diubah pada milestone berikutnya

| File | Lingkup yang disarankan |
|---|---|
| `app.py` | Perbaiki pemanggilan inferensi pada aksi “Jalankan deteksi”; rapikan alur state dan invalidasi cache; susun layar dan sidebar sesuai mockup; reset key widget; perbarui model/device aktif; cegah konten upload bernama sama memakai state lama. |
| `config.py` | Opsional: sentralisasi default IoU/max_det dan rentang/default kontrol agar nilai reset, UI, dan pemanggil inference satu sumber. |
| `src/detection.py` | Pertahankan penerusan parameter yang telah tersedia; ubah hanya bila pengujian menunjukkan kebutuhan spesifik (misalnya diagnostik hit max_det), bukan untuk menambah pipeline lain. |
| `src/enhancement.py` | Tidak perlu perubahan awal; konfigurasi independen sudah tersedia. Perubahan hanya jika ada kebutuhan parameter/validasi yang terukur dan diuji. |
| `src/preprocessing.py` | Tidak perlu perubahan awal; validasi/resize sudah terpisah. Pertimbangkan hanya jika desain pengendalian resize menjadi kebutuhan terukur. |
| `tests/` | Tambah tes alur yang memastikan tombol menjalankan dua inferensi, parameter terkirim, output ditampilkan, perubahan setting tidak memakai hasil stale, serta reset mengembalikan nilai widget dan pipeline. |
| `README.md` atau dokumentasi M7 | Perbarui instruksi alur setelah implementasi agar sesuai perilaku yang benar-benar diuji. |

## 10. Risiko regresi

- Menaikkan `imgsz` meningkatkan waktu dan memori inferensi CPU; efek lebih berat pada webcam/gambar besar.
- Menurunkan confidence atau menaikkan IoU dapat menambah false positive/box duplikat.
- Bilateral, CLAHE, dan Gamma dapat mengubah tekstur, luminansi, confidence, serta jumlah prediksi; hasil M5.2 memperingatkan bahwa Bilateral+CLAHE menurunkan metrik agregat pada evaluasi yang dilaporkan.
- Mengubah model aktif tanpa menginvalidasi hasil dapat membandingkan output dari checkpoint berbeda.
- Session-state key duplikat dapat membuat reset atau kontrol sidebar tampak berubah sementara nilai pipeline tidak berubah.
- Cache berdasarkan nama file saja berisiko menyajikan gambar/enhancement lama ketika konten file berbeda memiliki nama sama.
- Perombakan CSS Streamlit dapat menghilangkan navigasi sidebar, merusak kontras/accessibility, atau tidak sesuai saat sidebar tertutup.
- Perubahan layout pada layar kecil dapat memotong tabel, tombol, atau pasangan gambar.

## 11. Implementasi yang disarankan pada milestone berikutnya

Urutan minimal:

1. **Pulihkan workflow end-to-end terlebih dahulu**: dari layar enhancement, jalankan model aktif pada Original dan output enhancement final, simpan output, lalu navigasikan ke hasil hanya setelah inferensi sukses. Tampilkan error eksplisit bila pemuatan/inferensi gagal.
2. **Pastikan konsistensi state**: selaraskan key widget dan state parameter; invalidasi hasil saat file/model/parameter deteksi atau enhancement berubah; tangani upload konten baru dengan nama sama.
3. **Sesuaikan layar dengan mockup**: prioritaskan background, header, kartu langkah, metrik resize, status kondisional filter, tombol dan tabel ringkas; pindahkan informasi sekunder ke expander.
4. **Validasi terarah**: tes unit/integrasi untuk state dan parameter, smoke test satu gambar lokal yang representatif, serta inspeksi visual keenam keadaan mockup (tiga layar × sidebar terbuka/tertutup). Tidak perlu evaluasi dataset penuh untuk milestone UI.
5. **Baru setelah baseline berfungsi**, lakukan eksperimen ringan yang disetujui untuk satu/segmen gambar padat: baseline `conf=0.25`, `iou=0.45`, `max_det=300`, `imgsz=640`; ubah satu parameter per percobaan dan nilai recall bersama false positive, duplikasi, ukuran objek, serta waktu CPU.

Kesimpulan audit: perbedaan UI dari mockup dapat ditangani sebagai redesign terarah pada `app.py`, tetapi akar masalah terdekat yang harus dibereskan sebelum mengaudit kuantitas deteksi adalah tidak adanya pemanggilan inferensi dari alur aplikasi. Penyebab model gagal menemukan sebagian satwa di luar bug integrasi itu masih belum ditentukan oleh bukti yang tersedia.

# Peningkatan Deteksi Fibroid Uterus pada Citra Ultrasonografi Menggunakan Integrasi Lee Filter, Bilateral Filter, Morphological Closing, dan YOLOv8

## Status Dokumen

Dokumen ini disusun dari isi `docs/draft_fibroid_detection_bahasa_indonesia.docx` dan disesuaikan dengan kondisi project saat ini agar arah development selaras dengan kebutuhan penelitian.

## Kondisi Project Saat Ini

Struktur data yang tersedia saat ini:

- `images/train`
- `images/val`
- `images/test`
- `annotations/train.json`
- `annotations/val.json`
- `annotations/test.json`
- `viewer.py`
- `notebook.ipynb`

Fakta teknis yang sudah terverifikasi:

- Format anotasi saat ini adalah `COCO JSON`, bukan `YOLO txt`.
- File anotasi memuat `bbox` dan `segmentation`.
- Kelas yang terdeteksi di dataset saat ini adalah `miom` dan `fetal`.
- Script [viewer.py](/home/aran/dataset/viewer.py) saat ini sudah bisa:
  - membaca split `train`, `val`, `test`
  - membaca anotasi dari `annotations/*.json`
  - menampilkan `segmentation` outline
  - menampilkan label kelas pada citra

Hasil audit dataset saat ini:

- `train`: 784 gambar
  - `miom`: 540
  - `fetal`: 244
- `val`: 50 gambar
  - `miom`: 25
  - `fetal`: 25
- `test`: 3 gambar
  - `miom`: 2
  - `fetal`: 1

Implikasi metodologis dari audit ini:

- dataset saat ini memang valid sebagai `multi-class detection`
- distribusi `train` tidak seimbang karena kelas `miom` lebih dominan
- split `test` saat ini terlalu kecil untuk evaluasi penelitian yang kuat
- sebelum training final dan pelaporan hasil utama, split dataset perlu dibagi ulang agar evaluasi lebih representatif

## Catatan Penyesuaian Scope Penelitian

Draft penelitian berfokus pada deteksi `fibroid uterus/miom`. Namun dataset project saat ini memuat dua kelas, yaitu `miom` dan `fetal`.

Scope penelitian yang digunakan pada project ini ditetapkan sebagai:

- `multi-class detection`
- kelas `miom` tetap menjadi fokus utama penelitian
- kelas `fetal` digunakan sebagai kelas aktual yang memang tersedia pada dataset

Konsekuensinya:

- model dikembangkan untuk mendeteksi `miom` dan `fetal`
- analisis utama tetap menekankan performa deteksi `miom`
- performa kelas `fetal` tetap dilaporkan sebagai bagian dari hasil multi-class detection
- development dataset, preprocessing, training, dan evaluasi harus mempertahankan kedua kelas tersebut

## Abstrak

Fibroid uterus, atau leiomioma, merupakan salah satu tumor jinak yang paling umum terjadi pada perempuan usia reproduktif. Ultrasonografi banyak digunakan sebagai modalitas pencitraan awal karena bersifat non-invasif, relatif murah, mudah diakses, dan mampu menghasilkan citra secara real-time. Namun, deteksi fibroid secara otomatis pada citra ultrasonografi masih menghadapi tantangan seperti speckle noise, kontras citra yang rendah, batas lesi yang kurang jelas, serta variasi bentuk, ukuran, dan lokasi fibroid. Kondisi tersebut dapat menurunkan performa model deteksi objek berbasis deep learning apabila model dilatih langsung menggunakan citra ultrasound mentah.

Penelitian ini mengusulkan kerangka kerja peningkatan kualitas citra dan deteksi fibroid uterus dengan mengintegrasikan `Lee filter`, `bilateral filter`, `morphological closing`, dan `YOLOv8`. Lee filter digunakan untuk mereduksi speckle noise dengan tetap mempertahankan struktur lokal citra. Bilateral filter diterapkan untuk melakukan penghalusan citra sekaligus menjaga informasi tepi yang penting. Selanjutnya, morphological closing digunakan untuk memperbaiki kontinuitas area objek dengan mengisi celah kecil dan memperjelas batas region fibroid. Citra hasil peningkatan kemudian digunakan sebagai masukan pada model YOLOv8 untuk mendeteksi dan melokalisasi area fibroid.

Dalam implementasi project ini, dataset tersusun dalam split `train`, `val`, dan `test`, dengan anotasi format `COCO JSON` yang memuat `bounding box` dan `segmentation`. Penelitian ini menggunakan pendekatan `multi-class detection` dengan `miom` sebagai fokus utama dan `fetal` sebagai kelas aktual pendamping sesuai dataset. Evaluasi model dilakukan menggunakan `precision`, `recall`, `F1-score`, `mAP@0.5`, dan `mAP@0.5:0.95`. Selain itu, digunakan `ablation study` untuk membandingkan performa YOLOv8 tanpa preprocessing, YOLOv8 dengan masing-masing tahap preprocessing, dan YOLOv8 dengan pipeline preprocessing penuh.

## Kata Kunci

- deteksi fibroid uterus
- citra ultrasonografi
- Lee filter
- bilateral filter
- morphological closing
- YOLOv8
- computer-aided diagnosis
- deep learning
- reduksi speckle noise

## 1. Pendahuluan

Fibroid uterus merupakan tumor jinak yang berkembang pada jaringan otot polos rahim dan termasuk salah satu gangguan ginekologi yang paling sering ditemukan pada perempuan usia reproduktif. Walaupun bersifat jinak, fibroid dapat menimbulkan berbagai keluhan klinis seperti nyeri panggul, perdarahan uterus abnormal, gangguan kesuburan, hingga komplikasi pada kehamilan. Oleh karena itu, deteksi yang akurat dan sedini mungkin menjadi penting untuk membantu tenaga medis menentukan penanganan yang tepat.

Ultrasonografi merupakan metode pencitraan yang umum digunakan dalam pemeriksaan fibroid uterus karena aman, tidak menggunakan radiasi, biaya pemeriksaannya relatif terjangkau, dan dapat dilakukan secara real-time. Namun, kualitas citra ultrasound sering kali dipengaruhi oleh speckle noise, artefak pencitraan, kontras yang rendah, serta batas jaringan yang kurang tegas. Pada kasus fibroid, perbedaan intensitas antara jaringan fibroid dan jaringan miometrium di sekitarnya dapat terlihat samar, sehingga proses identifikasi menjadi lebih sulit.

Perkembangan deep learning telah membuka peluang besar dalam analisis citra medis. Salah satu pendekatan yang relevan adalah deteksi objek berbasis `YOLOv8`, yang memiliki kemampuan ekstraksi fitur multiskala, kecepatan inferensi yang baik, dan akurasi lokalisasi yang tinggi. Akan tetapi, performa model dapat menurun apabila citra masukan memiliki noise tinggi dan batas objek yang tidak jelas.

Untuk mengatasi masalah tersebut, preprocessing citra diperlukan sebelum tahap deteksi objek. `Lee filter` efektif untuk mereduksi speckle noise pada citra dengan karakteristik noise multiplikatif. `Bilateral filter` dapat menghaluskan area homogen tanpa menghilangkan tepi penting. `Morphological closing` berperan memperbaiki kontinuitas area objek, mengisi celah kecil, dan memperjelas struktur region yang terfragmentasi. Kombinasi ketiga metode ini diharapkan dapat meningkatkan kualitas citra ultrasound sebelum diproses oleh YOLOv8.

Berdasarkan kondisi tersebut, penelitian ini mengusulkan integrasi preprocessing klasik dan model deteksi modern untuk meningkatkan deteksi fibroid uterus pada citra ultrasonografi. Dalam konteks project ini, pengembangan dilakukan dalam skema `multi-class detection` karena data anotasi yang tersedia menggunakan format `COCO` dan memuat kelas `miom` serta `fetal`. Walaupun demikian, `miom` tetap menjadi fokus utama dalam interpretasi hasil penelitian.

## 2. Kontribusi Penelitian

- Mengusulkan pipeline preprocessing yang mengintegrasikan `Lee filter`, `bilateral filter`, dan `morphological closing` untuk peningkatan kualitas citra ultrasonografi.
- Menerapkan `YOLOv8` untuk mendeteksi dan melokalisasi area fibroid uterus secara otomatis pada citra ultrasound.
- Mengevaluasi pengaruh setiap tahapan preprocessing terhadap performa deteksi melalui skenario `ablation study`.
- Menyediakan kerangka kerja awal untuk pengembangan sistem bantu diagnosis fibroid uterus berbasis deep learning.
- Menyesuaikan implementasi penelitian dengan dataset aktual yang menggunakan `COCO JSON` dan memuat anotasi `bbox` serta `segmentation`.

## 3. Tujuan Penelitian

- Meningkatkan kualitas citra ultrasonografi sebelum proses deteksi objek.
- Mengukur dampak preprocessing terhadap performa deteksi multi-class menggunakan YOLOv8, dengan penekanan utama pada kelas `miom`.
- Menyusun pipeline eksperimen yang dapat direproduksi dari data mentah hingga evaluasi model.
- Menentukan apakah preprocessing klasik memberikan peningkatan performa yang signifikan dibanding baseline tanpa preprocessing.

## 4. Metodologi yang Diusulkan

### 4.1 Akuisisi dan Struktur Dataset

Dataset citra ultrasonografi telah dipisahkan ke dalam tiga subset:

- `train`
- `val`
- `test`

Anotasi tersedia pada:

- `annotations/train.json`
- `annotations/val.json`
- `annotations/test.json`

Format anotasi adalah `COCO`, dengan komponen:

- `images`
- `annotations`
- `categories`
- `bbox`
- `segmentation`

Implikasi teknis:

- jika training menggunakan YOLOv8 detection biasa, anotasi perlu dikonversi ke format yang sesuai atau diproses lewat pipeline yang mendukung COCO
- jika penelitian diperluas ke segmentasi, data `segmentation` sudah tersedia dan dapat dimanfaatkan

### 4.2 Tahap Preprocessing

Tahap preprocessing yang diusulkan:

1. `Lee filter`
   - mereduksi speckle noise
   - mempertahankan struktur lokal citra

2. `Bilateral filter`
   - menghaluskan citra
   - mempertahankan tepi objek

3. `Morphological closing`
   - memperbaiki area objek yang terputus
   - mengisi celah kecil
   - memperjelas batas region

Urutan pipeline yang direkomendasikan:

`citra asli -> Lee filter -> bilateral filter -> morphological closing -> input YOLOv8`

### 4.3 Deteksi Objek

Model utama yang digunakan adalah `YOLOv8`.

Skema implementasi yang digunakan pada development ini adalah:

- `multi-class detection`
- kelas yang dideteksi: `miom` dan `fetal`
- fokus analisis utama: performa deteksi `miom`
- analisis tambahan: performa kelas `fetal` sebagai representasi data aktual

Alasan pemilihan skema ini:

- sesuai dengan kondisi dataset yang benar-benar tersedia
- menghindari pembuangan informasi kelas aktual
- lebih konsisten untuk pengembangan pipeline training dan evaluasi yang realistis

### 4.4 Visualisasi dan Validasi Data

Tool yang sudah tersedia:

- [viewer.py](/home/aran/dataset/viewer.py): untuk membaca split dataset dan menampilkan anotasi `segmentation`
- [notebook.ipynb](/home/aran/dataset/notebook.ipynb): untuk eksplorasi manual jika diperlukan

Peran tool ini dalam penelitian:

- memverifikasi kecocokan gambar dan anotasi
- mengecek distribusi sampel per split
- membantu quality control anotasi sebelum training

## 5. Skenario Eksperimen

| Skenario | Pipeline |
| --- | --- |
| Baseline | YOLOv8 tanpa preprocessing |
| Eksperimen 1 | Lee filter + YOLOv8 |
| Eksperimen 2 | Bilateral filter + YOLOv8 |
| Eksperimen 3 | Morphological closing + YOLOv8 |
| Eksperimen 4 | Lee filter + bilateral filter + YOLOv8 |
| Eksperimen 5 | Lee filter + bilateral filter + morphological closing + YOLOv8 |

Tambahan skenario yang relevan dengan kondisi project:

| Skenario Tambahan | Tujuan |
| --- | --- |
| Training multi-class `miom` dan `fetal` | Menjadi skema utama sesuai data aktual |
| Analisis per kelas | Memisahkan performa `miom` sebagai fokus utama dan `fetal` sebagai kelas pendamping |
| Analisis menggunakan `segmentation` | Menilai potensi pengembangan ke task segmentasi |

## 6. Metrik Evaluasi

- `Precision`: proporsi prediksi positif yang benar
- `Recall`: kemampuan model menemukan seluruh objek target
- `F1-score`: keseimbangan antara precision dan recall
- `mAP@0.5`: metrik utama deteksi objek pada IoU 0.5
- `mAP@0.5:0.95`: evaluasi performa pada IoU bertingkat yang lebih ketat
- `Inference time`: untuk menilai kelayakan sistem pada skenario real-time atau near-real-time

### Hasil Eksperimen Awal yang Sudah Diperoleh

Eksperimen awal yang sudah berhasil dijalankan:

- skenario: `full`
- pipeline: `Lee filter + bilateral filter + morphological closing + YOLOv8`
- model: `yolov8n.pt`
- device: `CPU`
- epoch: `30`
- image size: `416`
- batch size: `4`
- durasi training: `0.392 jam` atau sekitar `23.5 menit`

Hasil validasi pada split `val`:

| Kelas | Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| all | 0.975 | 0.979 | 0.977 | 0.988 | 0.826 |
| miom | 0.956 | 0.958 | 0.957 | 0.981 | 0.807 |
| fetal | 0.993 | 1.000 | 0.996 | 0.995 | 0.846 |

Keterangan:

- `F1-score` dihitung dari `Precision` dan `Recall`
- hasil ini berasal dari `validation`, bukan evaluasi akhir pada `test set`
- interpretasi utama tetap difokuskan pada kelas `miom`

Hasil waktu inferensi:

- preprocess: `0.9 ms/image`
- inference: `64.7 ms/image`
- postprocess: `10.5 ms/image`
- total perkiraan: `76.1 ms/image`
- throughput perkiraan: sekitar `13.1 image/detik`

## 7. Rencana Development yang Selaras dengan Penelitian

Urutan development yang direkomendasikan:

1. `Audit data`
   - validasi jumlah gambar dan anotasi per split
   - pastikan distribusi kelas `miom` dan `fetal`

2. `Re-split dataset`
   - susun ulang split `train`, `val`, dan `test`
   - jaga distribusi kelas tetap representatif
   - hindari test set yang terlalu kecil

3. `Implementasi preprocessing`
   - buat modul preprocessing terpisah
   - hasil preprocessing disimpan terstruktur per split

4. `Konversi atau integrasi anotasi`
   - sesuaikan format anotasi dengan kebutuhan training YOLOv8
   - pastikan pipeline tidak merusak kesesuaian nama file

5. `Training baseline`
   - latih YOLOv8 multi-class tanpa preprocessing

6. `Training eksperimen`
   - jalankan seluruh skenario preprocessing

7. `Evaluasi`
   - bandingkan semua skenario dengan metrik yang konsisten
   - laporkan metrik keseluruhan dan metrik per kelas

8. `Analisis hasil`
   - identifikasi preprocessing paling efektif
   - prioritaskan interpretasi hasil pada kelas `miom`
   - nilai tradeoff antara akurasi dan waktu inferensi

## 8. Kebutuhan Implementasi Teknis

Supaya development benar-benar mengikuti dokumen penelitian ini, modul yang perlu ada berikutnya adalah:

- `preprocessing.py`
  - implementasi `Lee filter`
  - implementasi `bilateral filter`
  - implementasi `morphological closing`

- `prepare_dataset.py`
  - filtering kelas
  - konversi anotasi bila diperlukan
  - sinkronisasi output preprocessing dengan anotasi

- `train_yolov8.py`
  - baseline training
  - training per skenario eksperimen

- `evaluate.py`
  - hitung metrik evaluasi
  - bandingkan hasil baseline dan eksperimen

- `results/`
  - simpan model
  - simpan visualisasi
  - simpan tabel evaluasi

## 9. Kesimpulan Awal

Penelitian ini berpotensi memberikan kontribusi pada pengembangan sistem deteksi fibroid uterus berbasis citra ultrasonografi dengan menggabungkan preprocessing klasik dan model deteksi modern. Berdasarkan kondisi project saat ini, fondasi data dan visualisasi sudah tersedia, namun pipeline preprocessing dan training belum disusun penuh.

Penyesuaian paling penting adalah menjaga konsistensi antara fokus penelitian `deteksi miom` dan kondisi dataset aktual yang memuat kelas `miom` serta `fetal`. Karena itu, project ini menggunakan pendekatan `multi-class detection`, tetapi tetap menempatkan `miom` sebagai fokus utama analisis penelitian. Dengan dokumentasi ini, arah development dapat dibuat lebih terstruktur: mulai dari audit data, implementasi preprocessing, training baseline multi-class, ablation study, hingga evaluasi akhir per kelas.

Catatan tambahan dari audit aktual project:

- split `test` yang hanya berisi 3 gambar belum memadai untuk evaluasi utama penelitian
- re-split dataset menjadi kebutuhan teknis sebelum eksperimen utama dijalankan

Catatan tambahan dari hasil eksperimen awal:

- pipeline `full` sudah berhasil dijalankan end-to-end pada CPU
- hasil validasi awal menunjukkan performa yang sangat baik pada `miom` maupun `fetal`
- meskipun demikian, kesimpulan penelitian belum boleh hanya bergantung pada satu skenario
- eksperimen pembanding `baseline`, `lee`, `bilateral`, `closing`, dan `lee_bilateral` tetap perlu dijalankan agar kontribusi preprocessing dapat dibuktikan secara ilmiah

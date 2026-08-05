# Pengukuran Ukuran Miom dari Mask

## Ukuran yang dihitung

Script `scripts/measure_masks.py` menghitung:

- `area`: luas poligon miom;
- `perimeter`: panjang keliling kontur;
- `major_axis`: sisi terpanjang dari rotated minimum-area rectangle;
- `minor_axis`: sisi terpendek dari rotated minimum-area rectangle;
- `equivalent_diameter`: diameter lingkaran yang memiliki luas sama dengan mask.

Sumbu panjang dan pendek mengikuti orientasi objek, bukan lebar/tinggi gambar.
Pada preview, garis hijau menunjukkan sumbu panjang dan garis cyan menunjukkan
sumbu pendek.

## Sumber pengukuran

Tersedia dua mode:

1. `COCO ground truth`: mengukur poligon anotasi untuk validasi metode.
2. `YOLOv8-Seg prediction`: mengukur mask yang diprediksi model pada citra baru.

Hasil akhir sistem harus menggunakan mode prediksi. Ground truth digunakan
sebagai pembanding dan untuk memeriksa kewajaran perhitungan.

## Temuan pada field COCO `area`

Pada dataset sumber, field COCO `area` sesuai dengan luas bounding box, bukan
luas poligon segmentasi. Karena itu script sengaja tidak memakai field tersebut.
Luas mask dihitung ulang langsung dari titik poligon menggunakan
`cv2.contourArea`.

## Varian augmentasi

Beberapa file berasal dari citra sumber yang sama. Gunakan
`--unique-source-only` agar satu objek tidak dihitung berulang dalam rekap.
Identitas sumber diperoleh dari nama file sebelum suffix `.rf.<hash>`.

Mode ini memilih satu varian representatif per sumber. Untuk pengukuran klinis,
citra asli sebelum augmentasi tetap lebih disarankan.

## Satuan

Tanpa metadata skala, hasil hanya berupa panjang dalam `px` dan luas dalam
`px²`. Jika pixel spacing diketahui, gunakan:

```bash
--pixel-spacing-mm 0.2
```

atau untuk spacing baris dan kolom berbeda:

```bash
--pixel-spacing-mm 0.2 0.18
```

Pixel spacing tidak boleh ditebak dari resolusi 512×512. Nilai tersebut harus
berasal dari metadata DICOM, kalibrasi perangkat USG, atau informasi skala yang
dapat dipertanggungjawabkan.

## Batasan

- Sumbu panjang/pendek adalah ukuran geometris mask, bukan otomatis ukuran
  klinis yang ditetapkan dokter.
- Pengukuran prediksi bergantung pada kualitas mask model.
- Volume tidak dihitung karena citra 2D tidak menyediakan dimensi ketiga.
- Hasil memerlukan validasi tenaga medis sebelum digunakan secara klinis.

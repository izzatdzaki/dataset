# Pengukuran Miom dari Hasil Deteksi

Dokumen ini menjelaskan cara memakai [measure_miom.py](/home/aran/dataset/measure_miom.py) untuk menghitung luas `miom` dari hasil prediksi YOLOv8.

## Kemampuan Saat Ini

Script saat ini mendukung:

- deteksi `miom` dari model YOLOv8 `.pt`
- pengukuran `ground-truth` dari anotasi `COCO segmentation`
- perhitungan `luas bbox` dalam `px²`
- perhitungan `luas segmentasi` yang lebih akurat daripada bbox
- perhitungan `luas nyata` dalam `mm²` jika `pixel spacing` tersedia
- output hasil ke file `CSV`
- preview gambar beranotasi ukuran `miom`
- estimasi opsional `volume`, `massa`, dan `berat`

## Batasan Penting

- model yang dipakai saat ini adalah `YOLOv8 detection`, jadi luas yang dihitung berasal dari `bounding box`
- untuk mode `ground-truth COCO`, luas diambil dari poligon `segmentation`, jadi lebih akurat daripada bbox
- jika nanti model di-upgrade ke `YOLOv8 segmentation`, kolom `area_mask_px2` dan `area_mask_mm2` pada mode prediksi akan otomatis lebih berguna
- `massa` dan `berat` bukan hasil klinis langsung, tetapi estimasi berbasis asumsi
- tanpa `pixel spacing`, script hanya bisa menghitung luas dalam satuan piksel

## Contoh 1. Hitung Luas BBox Miom

```bash
python3 measure_miom.py \
  --model runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt \
  --source yolo_dataset/images/test \
  --output-csv miom_measurements.csv \
  --save-preview-dir miom_preview
```

Output utama:

- `miom_measurements.csv`
- folder preview `miom_preview`

## Contoh 1B. Hitung Luas Miom dari Ground-Truth COCO Segmentation

Mode ini tidak menjalankan inferensi model. Luas `miom` dihitung langsung dari poligon `segmentation` pada anotasi COCO.

```bash
python3 measure_miom.py \
  --coco-annotation-json resplit_dataset/annotations/test.json \
  --image-dir resplit_dataset/images/test \
  --output-csv miom_gt_measurements.csv \
  --save-preview-dir miom_gt_preview
```

Mode ini menghasilkan:

- `area_bbox_px2` dari bbox anotasi
- `area_mask_px2` dari poligon segmentasi

Untuk dataset Anda, `area_mask_px2` ini adalah metrik luas yang lebih akurat daripada `area_bbox_px2`.

## Contoh 2. Hitung Luas Nyata Jika Skala Tersedia

Jika diketahui `pixel spacing` isotropik, misalnya `0.2 mm/pixel`:

```bash
python3 measure_miom.py \
  --model runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt \
  --source yolo_dataset/images/test \
  --pixel-spacing-mm 0.2 \
  --output-csv miom_measurements_mm2.csv
```

Jika diketahui `row` dan `col` berbeda:

```bash
python3 measure_miom.py \
  --model runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt \
  --source yolo_dataset/images/test \
  --pixel-spacing-mm 0.2 0.2 \
  --output-csv miom_measurements_mm2.csv
```

## Contoh 3. Estimasi Volume dan Massa

Contoh berikut menghitung estimasi volume ellipsoid dengan asumsi sumbu ketiga sama dengan sisi minor bbox, lalu mengubahnya menjadi estimasi massa/berat dengan densitas `1.05 g/cm³`:

```bash
python3 measure_miom.py \
  --model runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt \
  --source yolo_dataset/images/test \
  --pixel-spacing-mm 0.2 \
  --depth-mm-mode same-minor \
  --density-g-cm3 1.05 \
  --output-csv miom_measurements_estimated.csv
```

Alternatif bila sumbu ketiga ingin ditentukan manual:

```bash
python3 measure_miom.py \
  --model runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/weights/best.pt \
  --source yolo_dataset/images/test \
  --pixel-spacing-mm 0.2 \
  --depth-mm-mode fixed \
  --depth-mm 35 \
  --density-g-cm3 1.05 \
  --output-csv miom_measurements_estimated.csv
```

## Kolom Penting di CSV

- `area_bbox_px2` : luas bbox dalam piksel persegi
- `area_bbox_mm2` : luas bbox dalam milimeter persegi
- `area_mask_px2` : luas mask dalam piksel persegi
- `area_mask_mm2` : luas mask dalam milimeter persegi
- `measurement_source` : sumber pengukuran, misalnya `yolo_prediction` atau `coco_segmentation_ground_truth`
- `volume_cm3_est` : estimasi volume
- `mass_g_est` : estimasi massa
- `weight_g_est` : estimasi berat

## Rekomendasi Praktis

- untuk kondisi project saat ini, gunakan `area_mask_px2` atau `area_mask_mm2` dari mode `COCO ground-truth` bila Anda ingin ukuran miom yang paling akurat dari data anotasi
- gunakan mode `YOLO prediction` bila tujuan Anda adalah mengukur hasil deteksi model, bukan ukuran ground-truth
- gunakan `volume/massa/berat` hanya jika Anda benar-benar memiliki skala citra dan asumsi klinis yang jelas
- bila target akhir adalah pengukuran yang lebih akurat, arah pengembangan berikutnya adalah `YOLOv8 segmentation`

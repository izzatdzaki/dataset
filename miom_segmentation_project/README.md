# Segmentasi Miom pada Citra Ultrasonografi

Proyek ini adalah versi terpisah dari pipeline object detection lama. Target
utamanya adalah **instance segmentation**, sehingga keluaran model mengikuti
kontur miom/fetal dan bukan hanya bounding box.

## Keputusan data

- Sumber data: `../normalized_dataset`
- Kelas: `miom` dan `fetal`
- Unit split: citra sumber sebelum suffix augmentasi Roboflow `.rf.<hash>`
- Rasio target: 70% train, 15% validation, 15% test
- Seed default: 42
- Semua varian dari satu citra sumber wajib berada dalam split yang sama
- Model dipilih menggunakan validation set dan hasil akhir dilaporkan dari test
  set yang tidak dipakai selama training

Miom tetap menjadi fokus analisis. Fetal dipertahankan sebagai kelas kedua agar
model juga mengenali objek fetal yang memang tersedia pada dataset.

## Struktur

```text
miom_segmentation_project/
├── data/
│   ├── coco_grouped/          # COCO hasil split berbasis sumber
│   ├── preprocessed/          # enam skenario preprocessing
│   └── yolo_seg/              # label poligon YOLO segmentation
├── docs/
│   ├── pengukuran_mask.md
│   ├── perbandingan_yolov8_yolo26.md
│   └── menjalankan_training_final.md
├── outputs/
│   ├── runs/
│   │   ├── segment/           # hasil training
│   │   └── segment_eval/      # hasil evaluasi
│   ├── reports/               # CSV, laporan, dan grafik
│   └── previews/              # preview mask dan pengukuran
├── scripts/
│   ├── prepare_grouped_coco.py
│   ├── preprocess_dataset.py
│   ├── convert_coco_to_yolo_seg.py
│   ├── benchmark_latency.py
│   ├── measure_masks.py
│   ├── preview_coco_masks.py
│   ├── train_segmentation.py
│   ├── evaluate_segmentation.py
│   ├── generate_pilot_comparison_report.py
│   └── run_training_and_test.sh
└── requirements.txt
```

## Menyiapkan ulang data

Jalankan dari folder proyek ini dengan environment proyek induk:

```bash
../.venv/bin/python scripts/prepare_grouped_coco.py \
  --dataset-dir ../normalized_dataset \
  --output-dir data/coco_grouped
```

Kemudian bangun seluruh skenario preprocessing dan label segmentasinya:

```bash
for scenario in baseline lee bilateral closing lee_bilateral full; do
  ../.venv/bin/python scripts/preprocess_dataset.py \
    --dataset-dir data/coco_grouped \
    --output-dir data/preprocessed \
    --scenario "$scenario"

  ../.venv/bin/python scripts/convert_coco_to_yolo_seg.py \
    --dataset-dir "data/preprocessed/$scenario" \
    --output-dir "data/yolo_seg/$scenario" \
    --dataset-name "miom_fetal_${scenario}_seg"
done
```

## Training

Cara paling ringkas untuk training, validation, dan test otomatis:

```bash
bash scripts/run_training_and_test.sh yolov8 100
```

Panduan lengkap tersedia di
[`docs/menjalankan_training_final.md`](docs/menjalankan_training_final.md).

Contoh training skenario `full`:

```bash
../.venv/bin/python scripts/train_segmentation.py \
  --data data/yolo_seg/full/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario full
```

Gunakan model `best.pt`, bukan `last.pt`, untuk evaluasi akhir.

## Evaluasi test set

```bash
../.venv/bin/python scripts/evaluate_segmentation.py \
  --model outputs/runs/segment/full_miom_fetal_seg/weights/best.pt \
  --data data/yolo_seg/full/data.yaml \
  --split test \
  --device cpu
```

Metrik utama:

- mask mAP50-95
- mask mAP50
- mask precision dan recall
- metrik per kelas, terutama kelas `miom`

## Preview kontur anotasi

Ketebalan kontur dapat diatur dengan `--border-width`. Default proyek adalah
`1.2`, tanpa outline bertumpuk dan tanpa marker pada setiap titik poligon.

```bash
../.venv/bin/python scripts/preview_coco_masks.py \
  --dataset-dir data/coco_grouped \
  --split test \
  --target-class miom \
  --border-width 1.2 \
  --output outputs/reports/ground_truth_miom_masks.png
```

## Pengukuran miom dari mask

Ukuran dihitung dari kontur mask, bukan dari bounding box. Output meliputi luas,
keliling, sumbu panjang, sumbu pendek, dan diameter ekuivalen.

Contoh mengukur ground truth dalam piksel:

```bash
../.venv/bin/python scripts/measure_masks.py \
  --coco-annotation-json data/coco_grouped/annotations/test.json \
  --image-dir data/coco_grouped/images/test \
  --target-class miom \
  --unique-source-only \
  --output-csv outputs/reports/miom_ground_truth_measurements.csv \
  --save-preview-dir outputs/previews/miom_measurement
```

Jika pixel spacing diketahui, misalnya `0.2 mm/pixel`, tambahkan:

```bash
--pixel-spacing-mm 0.2
```

Contoh mengukur mask hasil prediksi:

```bash
../.venv/bin/python scripts/measure_masks.py \
  --model outputs/runs/segment/full_miom_fetal_seg/weights/best.pt \
  --source data/yolo_seg/full/images/test \
  --target-class miom \
  --unique-source-only \
  --output-csv outputs/reports/miom_prediction_measurements.csv \
  --save-preview-dir outputs/previews/miom_prediction
```

## Catatan klinis

Luas mask masih dalam `px²`. Konversi ke `mm²` hanya boleh dilakukan jika
pixel spacing citra diketahui. Estimasi volume memerlukan dimensi ketiga dan
tidak boleh dianggap sebagai ukuran klinis tanpa asumsi yang tervalidasi.

Definisi ukuran, penanganan varian augmentasi, dan batasan metode dijelaskan di
[`docs/pengukuran_mask.md`](docs/pengukuran_mask.md).

## Perbandingan YOLOv8 dan YOLO26

Perbandingan akurasi dan latency dijelaskan di
[`docs/perbandingan_yolov8_yolo26.md`](docs/perbandingan_yolov8_yolo26.md).
Benchmark latency menggunakan batch 1, warmup, dan beberapa pengulangan pada
gambar test yang sama.

Laporan pilot dapat dibuat ulang langsung dari CSV aktual:

```bash
python scripts/generate_pilot_comparison_report.py
```

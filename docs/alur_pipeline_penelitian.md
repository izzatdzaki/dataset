# Alur Pipeline Penelitian dan Perintah Eksekusi

## Tujuan Dokumen

Dokumen ini merangkum alur kerja teknis project dari awal sampai akhir agar implementasi tetap selaras dengan [penelitian.md](/home/aran/dataset/docs/penelitian.md).

Scope penelitian final:

- `multi-class detection`
- kelas utama: `miom`
- kelas pendamping sesuai data aktual: `fetal`
- model utama: `YOLOv8`
- preprocessing utama: `Lee filter + bilateral filter + morphological closing`

## Ringkasan Alur Final

Urutan kerja final yang digunakan pada project ini:

1. siapkan dataset COCO mentah
2. normalisasi kategori COCO bila ada label duplikat
3. audit distribusi kelas
4. re-split dataset menjadi `train`, `val`, `test`
5. preprocessing citra
6. validasi visual hasil preprocessing dan anotasi
7. konversi COCO ke format YOLO
8. training YOLOv8
9. evaluasi hasil

## Catatan Penting Sebelum Menjalankan Command

- Jalankan command dalam `satu baris`, atau gunakan `\` untuk multiline.
- Jika memakai `\`, jangan beri spasi setelah `\`.
- Gunakan environment virtual:

```bash
source .venv/bin/activate
```

## Struktur File Script yang Digunakan

Script yang dipakai dalam pipeline ini:

- [prepare_dataset.py](/home/aran/dataset/prepare_dataset.py)
- [normalize_coco_categories.py](/home/aran/dataset/normalize_coco_categories.py)
- [resplit_coco.py](/home/aran/dataset/resplit_coco.py)
- [preprocessing.py](/home/aran/dataset/preprocessing.py)
- [viewer.py](/home/aran/dataset/viewer.py)
- [convert_coco_to_yolo.py](/home/aran/dataset/convert_coco_to_yolo.py)
- [train_yolov8.py](/home/aran/dataset/train_yolov8.py)

Dokumen utama penelitian:

- [penelitian.md](/home/aran/dataset/docs/penelitian.md)

## Dataset Akhir yang Dipakai

Dataset kerja yang dipilih untuk pipeline akhir:

- dataset sumber: `/home/aran/dataset/fix.v4i.coco`

Temuan penting dari dataset sumber:

- format: `COCO Roboflow`
- anotasi berada di dalam masing-masing split:
  - `train/_annotations.coco.json`
  - `test/_annotations.coco.json`
- ada duplikasi kategori:
  - `miom` pada `category_id=0`
  - `fetal` pada `category_id=1`
  - `miom` pada `category_id=2`

Karena itu dataset harus dinormalisasi dulu sebelum training.

## Tahap 1. Normalisasi Kategori COCO

Tujuan:

- menggabungkan dua `category_id` yang sama-sama bernama `miom`
- mempertahankan `fetal` sebagai kelas terpisah

Command:

```bash
python3 normalize_coco_categories.py --dataset-dir /home/aran/dataset/fix.v4i.coco --output-dir /home/aran/dataset/normalized_dataset
```

Output:

- `/home/aran/dataset/normalized_dataset/train`
- `/home/aran/dataset/normalized_dataset/test`

Hasil normalisasi kategori:

- `miom -> id 0`
- `fetal -> id 1`

## Tahap 2. Audit Dataset Setelah Normalisasi

Tujuan:

- memastikan jumlah kelas dan distribusi gambar setelah normalisasi

Command:

```bash
python3 prepare_dataset.py --dataset-dir /home/aran/dataset/normalized_dataset --splits train test
```

Hasil yang diharapkan:

- split `train` dan `test` terbaca
- kategori hanya `2`
- tidak ada lagi duplikasi `miom`

## Tahap 3. Re-split Dataset Menjadi train/val/test

Tujuan:

- membuat split evaluasi yang lebih layak
- tidak bergantung pada `test` sumber yang terlalu kecil

Command:

```bash
python3 resplit_coco.py --dataset-dir /home/aran/dataset/normalized_dataset --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --output-dir /home/aran/dataset/resplit_dataset
```

Output:

- `/home/aran/dataset/resplit_dataset/images/train`
- `/home/aran/dataset/resplit_dataset/images/val`
- `/home/aran/dataset/resplit_dataset/images/test`
- `/home/aran/dataset/resplit_dataset/annotations/train.json`
- `/home/aran/dataset/resplit_dataset/annotations/val.json`
- `/home/aran/dataset/resplit_dataset/annotations/test.json`

Hasil distribusi final yang sudah diperoleh:

- `train`: 173 gambar
  - `miom`: 113
  - `fetal`: 60
- `val`: 37 gambar
  - `miom`: 24
  - `fetal`: 13
- `test`: 39 gambar
  - `miom`: 25
  - `fetal`: 14

## Tahap 4. Audit Dataset Hasil Re-split

Tujuan:

- memastikan split final valid sebelum preprocessing dan training

Command:

```bash
python3 prepare_dataset.py --dataset-dir /home/aran/dataset/resplit_dataset --splits train val test --output-csv audit_resplit.csv
```

Catatan:

- bila `dataset_audit.csv` gagal ditulis karena permission, gunakan `--output-csv` dengan nama file baru

## Tahap 5. Preprocessing Citra

Tujuan:

- menerapkan preprocessing sesuai metodologi penelitian
- pipeline utama: `Lee filter -> bilateral filter -> morphological closing`

Dependency:

```bash
python3 -m pip install opencv-python numpy pillow
```

Command preprocessing utama:

```bash
python3 preprocessing.py --dataset-dir /home/aran/dataset/resplit_dataset --scenario full --splits train val test
```

Output:

- `/home/aran/dataset/preprocessed_dataset/full/images/train`
- `/home/aran/dataset/preprocessed_dataset/full/images/val`
- `/home/aran/dataset/preprocessed_dataset/full/images/test`
- `/home/aran/dataset/preprocessed_dataset/full/annotations/train.json`
- `/home/aran/dataset/preprocessed_dataset/full/annotations/val.json`
- `/home/aran/dataset/preprocessed_dataset/full/annotations/test.json`

Skenario lain yang tersedia:

- `baseline`
- `lee`
- `bilateral`
- `closing`
- `lee_bilateral`
- `full`

## Tahap 6. Validasi Visual Hasil Preprocessing

Tujuan:

- memastikan anotasi dan gambar hasil preprocessing tetap sinkron

Command contoh:

```bash
python3 viewer.py --dataset-dir /home/aran/dataset/preprocessed_dataset/full --split test --target-class miom --index 0 --label-dir /home/aran/dataset/preprocessed_dataset/full/annotations
```

Catatan:

- viewer mendukung layout:
  - `images/<split> + annotations/<split>.json`
  - atau layout Roboflow COCO langsung per split
- untuk dataset ini, task utama tetap `bbox detection`
- `segmentation` tidak dijadikan target utama penelitian

## Tahap 7. Konversi COCO ke YOLO

Tujuan:

- menyesuaikan dataset agar langsung bisa dipakai oleh Ultralytics YOLOv8 detection

Command:

```bash
python3 convert_coco_to_yolo.py --dataset-dir /home/aran/dataset/preprocessed_dataset/full --output-dir /home/aran/dataset/yolo_dataset
```

Output:

- `/home/aran/dataset/yolo_dataset/images/train`
- `/home/aran/dataset/yolo_dataset/images/val`
- `/home/aran/dataset/yolo_dataset/images/test`
- `/home/aran/dataset/yolo_dataset/labels/train`
- `/home/aran/dataset/yolo_dataset/labels/val`
- `/home/aran/dataset/yolo_dataset/labels/test`
- `/home/aran/dataset/yolo_dataset/data.yaml`

## Tahap 8. Training YOLOv8 di CPU

Karena perangkat saat ini tidak memiliki GPU NVIDIA, training dijalankan di CPU.

Rekomendasi awal untuk CPU:

- model: `yolov8n.pt`
- image size: `416`
- batch: `4`
- epoch awal: `30`

Dependency:

```bash
python3 -m pip install ultralytics
```

Command training awal:

```bash
python3 train_yolov8.py --data /home/aran/dataset/yolo_dataset/data.yaml --model yolov8n.pt --epochs 30 --imgsz 416 --batch 4 --device cpu --scenario full --name miom_fetal_cpu
```

Hasil training awal yang sudah diperoleh:

- skenario: `full`
- durasi training: `0.392 jam`
- hasil disimpan di:
  - [full_miom_fetal_cpu](/home/aran/dataset/runs/detect/runs_yolov8/full_miom_fetal_cpu)
  - [best.pt](/home/aran/dataset/runs/detect/runs_yolov8/full_miom_fetal_cpu/weights/best.pt)
  - [last.pt](/home/aran/dataset/runs/detect/runs_yolov8/full_miom_fetal_cpu/weights/last.pt)

Ringkasan metrik validasi:

| Kelas | Precision | Recall | F1-score | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- | --- |
| all | 0.975 | 0.979 | 0.977 | 0.988 | 0.826 |
| miom | 0.956 | 0.958 | 0.957 | 0.981 | 0.807 |
| fetal | 0.993 | 1.000 | 0.996 | 0.995 | 0.846 |

Ringkasan kecepatan:

- preprocess: `0.9 ms/image`
- inference: `64.7 ms/image`
- postprocess: `10.5 ms/image`
- total: `76.1 ms/image`
- throughput: sekitar `13.1 image/detik`

Command training lanjutan untuk eksperimen lebih serius:

```bash
python3 train_yolov8.py --data /home/aran/dataset/yolo_dataset/data.yaml --model yolov8n.pt --epochs 100 --imgsz 512 --batch 4 --device cpu --scenario full --name miom_fetal_cpu_final
```

## Tahap 9. Skenario Eksperimen Penelitian

Skenario yang selaras dengan [penelitian.md](/home/aran/dataset/docs/penelitian.md):

1. `baseline`
   - tanpa preprocessing
2. `lee`
   - Lee filter + YOLOv8
3. `bilateral`
   - bilateral filter + YOLOv8
4. `closing`
   - morphological closing + YOLOv8
5. `lee_bilateral`
   - Lee filter + bilateral filter + YOLOv8
6. `full`
   - Lee filter + bilateral filter + morphological closing + YOLOv8

Alur eksekusi per skenario:

1. jalankan `preprocessing.py` dengan `--scenario` yang sesuai
2. konversi output preprocessing ke YOLO
3. jalankan `train_yolov8.py`
4. bandingkan hasil antarskenario

## Tahap 10. Metrik Evaluasi

Metrik utama yang digunakan:

- `Precision`
- `Recall`
- `F1-score`
- `mAP@0.5`
- `mAP@0.5:0.95`
- `Inference time`

Penekanan analisis:

- hasil keseluruhan multi-class dilaporkan
- fokus interpretasi utama tetap pada kelas `miom`
- kelas `fetal` tetap dievaluasi sebagai bagian dari kondisi data aktual

## Rangkuman Perintah Inti

### 1. Normalisasi kategori

```bash
python3 normalize_coco_categories.py --dataset-dir /home/aran/dataset/fix.v4i.coco --output-dir /home/aran/dataset/normalized_dataset
```

### 2. Re-split dataset

```bash
python3 resplit_coco.py --dataset-dir /home/aran/dataset/normalized_dataset --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 --output-dir /home/aran/dataset/resplit_dataset
```

### 3. Audit hasil split

```bash
python3 prepare_dataset.py --dataset-dir /home/aran/dataset/resplit_dataset --splits train val test --output-csv audit_resplit.csv
```

### 4. Preprocessing utama

```bash
python3 preprocessing.py --dataset-dir /home/aran/dataset/resplit_dataset --scenario full --splits train val test
```

### 5. Konversi ke YOLO

```bash
python3 convert_coco_to_yolo.py --dataset-dir /home/aran/dataset/preprocessed_dataset/full --output-dir /home/aran/dataset/yolo_dataset
```

### 6. Training YOLOv8 di CPU

```bash
python3 train_yolov8.py --data /home/aran/dataset/yolo_dataset/data.yaml --model yolov8n.pt --epochs 30 --imgsz 416 --batch 4 --device cpu --scenario full --name miom_fetal_cpu
```

## Posisi Pipeline Saat Ini

Status terakhir pipeline yang sudah tercapai:

- kategori dataset sudah dinormalisasi
- dataset sudah di-split ulang ke `train/val/test`
- preprocessing skenario `full` sudah selesai
- konversi YOLO sudah siap dipakai untuk training
- training CPU skenario `full` selama `30 epoch` sudah selesai
- model awal dan metrik validasi sudah tersedia

## Langkah Berikutnya

Urutan berikutnya yang direkomendasikan:

1. evaluasi model terbaik pada split `test`
2. jalankan training untuk skenario `baseline`
3. jalankan training untuk skenario `lee`
4. jalankan training untuk skenario `bilateral`
5. jalankan training untuk skenario `closing`
6. jalankan training untuk skenario `lee_bilateral`
7. susun tabel perbandingan hasil seluruh skenario

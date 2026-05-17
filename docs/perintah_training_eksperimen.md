# Perintah Training Eksperimen YOLOv8

Dokumen ini berisi urutan perintah untuk menjalankan training skenario utama `full` dan eksperimen pembanding `baseline`, `lee`, `bilateral`, `closing`, serta `lee_bilateral`.

Jalankan semua perintah dari root project:

```bash
cd /home/aran/dataset
```

Konfigurasi training dibuat sama untuk semua skenario agar hasilnya bisa dibandingkan:

- model awal: `yolov8n.pt`
- epoch: `100`
- image size: `416`
- batch: `4`
- device: `cpu`
- split validasi: `val`
- kelas: `miom`, `fetal`

Jika hanya ingin uji cepat, ubah `--epochs 100` menjadi `--epochs 30`.

## 1. Skenario Full

Pipeline: `Lee filter + bilateral filter + morphological closing + YOLOv8`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario full \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/full \
  --output-dir /home/aran/dataset/yolo_datasets/full \
  --dataset-name miom_fetal_full
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/full/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario full \
  --name miom_fetal_cpu_100e
```

## 2. Baseline

Pipeline: `YOLOv8 tanpa preprocessing tambahan`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario baseline \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/baseline \
  --output-dir /home/aran/dataset/yolo_datasets/baseline \
  --dataset-name miom_fetal_baseline
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/baseline/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario baseline \
  --name miom_fetal_cpu_100e
```

## 3. Lee

Pipeline: `Lee filter + YOLOv8`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario lee \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/lee \
  --output-dir /home/aran/dataset/yolo_datasets/lee \
  --dataset-name miom_fetal_lee
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/lee/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario lee \
  --name miom_fetal_cpu_100e
```

## 4. Bilateral

Pipeline: `bilateral filter + YOLOv8`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario bilateral \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/bilateral \
  --output-dir /home/aran/dataset/yolo_datasets/bilateral \
  --dataset-name miom_fetal_bilateral
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/bilateral/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario bilateral \
  --name miom_fetal_cpu_100e
```

## 5. Closing

Pipeline: `morphological closing + YOLOv8`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario closing \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/closing \
  --output-dir /home/aran/dataset/yolo_datasets/closing \
  --dataset-name miom_fetal_closing
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/closing/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario closing \
  --name miom_fetal_cpu_100e
```

## 6. Lee Bilateral

Pipeline: `Lee filter + bilateral filter + YOLOv8`.

```bash
python3 preprocessing.py \
  --dataset-dir /home/aran/dataset/resplit_dataset \
  --output-dir /home/aran/dataset/preprocessed_dataset \
  --scenario lee_bilateral \
  --splits train val test
```

```bash
python3 convert_coco_to_yolo.py \
  --dataset-dir /home/aran/dataset/preprocessed_dataset/lee_bilateral \
  --output-dir /home/aran/dataset/yolo_datasets/lee_bilateral \
  --dataset-name miom_fetal_lee_bilateral
```

```bash
python3 train_yolov8.py \
  --data /home/aran/dataset/yolo_datasets/lee_bilateral/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 416 \
  --batch 4 \
  --device cpu \
  --scenario lee_bilateral \
  --name miom_fetal_cpu_100e
```

## Perintah Ringkas Semua Skenario

Gunakan ini jika ingin menjalankan preprocessing dan konversi semua skenario terlebih dahulu.

```bash
for scenario in full baseline lee bilateral closing lee_bilateral; do
  python3 preprocessing.py \
    --dataset-dir /home/aran/dataset/resplit_dataset \
    --output-dir /home/aran/dataset/preprocessed_dataset \
    --scenario "$scenario" \
    --splits train val test

  python3 convert_coco_to_yolo.py \
    --dataset-dir "/home/aran/dataset/preprocessed_dataset/$scenario" \
    --output-dir "/home/aran/dataset/yolo_datasets/$scenario" \
    --dataset-name "miom_fetal_$scenario"
done
```

Setelah itu, jalankan training semua skenario secara berurutan:

```bash
for scenario in full baseline lee bilateral closing lee_bilateral; do
  python3 train_yolov8.py \
    --data "/home/aran/dataset/yolo_datasets/$scenario/data.yaml" \
    --model yolov8n.pt \
    --epochs 100 \
    --imgsz 416 \
    --batch 4 \
    --device cpu \
    --scenario "$scenario" \
    --name miom_fetal_cpu_100e
done
```

## Lokasi Output

Hasil training tersimpan di:

```text
/home/aran/dataset/runs/detect/runs_yolov8/
```

Nama folder run yang diharapkan:

```text
full_miom_fetal_cpu_100e
baseline_miom_fetal_cpu_100e
lee_miom_fetal_cpu_100e
bilateral_miom_fetal_cpu_100e
closing_miom_fetal_cpu_100e
lee_bilateral_miom_fetal_cpu_100e
```

Jika nama folder sudah ada, Ultralytics biasanya membuat suffix otomatis seperti `-2` atau angka tambahan.

## Cek Metrik Akhir

Untuk melihat baris metrik terakhir dari masing-masing skenario:

```bash
for run in \
  full_miom_fetal_cpu_100e \
  baseline_miom_fetal_cpu_100e \
  lee_miom_fetal_cpu_100e \
  bilateral_miom_fetal_cpu_100e \
  closing_miom_fetal_cpu_100e \
  lee_bilateral_miom_fetal_cpu_100e; do
  echo "== $run =="
  tail -n 1 "/home/aran/dataset/runs/detect/runs_yolov8/$run/results.csv"
done
```

Kolom penting di `results.csv`:

- `metrics/precision(B)`
- `metrics/recall(B)`
- `metrics/mAP50(B)`
- `metrics/mAP50-95(B)`



Nanti akan ada folder masing-masing skenario/pembanding.

  Untuk dataset hasil preprocessing:

  preprocessed_dataset/full
  preprocessed_dataset/baseline
  preprocessed_dataset/lee
  preprocessed_dataset/bilateral
  preprocessed_dataset/closing
  preprocessed_dataset/lee_bilateral

  Untuk dataset format YOLO:

  yolo_datasets/full
  yolo_datasets/baseline
  yolo_datasets/lee
  yolo_datasets/bilateral
  yolo_datasets/closing
  yolo_datasets/lee_bilateral

  Untuk hasil training:

  runs/detect/runs_yolov8/full_miom_fetal_cpu_100e
  runs/detect/runs_yolov8/baseline_miom_fetal_cpu_100e
  runs/detect/runs_yolov8/lee_miom_fetal_cpu_100e
  runs/detect/runs_yolov8/bilateral_miom_fetal_cpu_100e
  runs/detect/runs_yolov8/closing_miom_fetal_cpu_100e
  runs/detect/runs_yolov8/lee_bilateral_miom_fetal_cpu_100e
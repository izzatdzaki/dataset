# Optimasi Lanjutan YOLO26s untuk Segmentasi Miom

Folder ini dipakai untuk eksperimen lanjutan setelah `miom_segmentation_structure_upgrade/`, tanpa mengganggu hasil yang sudah final.

## Tujuan

Fokus optimasi berikut dipilih karena paling realistis untuk menaikkan hasil dari model terbaik saat ini (`improved_yolo26s_640_mr2`):

1. **augmentasi lebih ringan** agar citra USG tetap realistis
2. **tanpa early stopping patience** agar model berjalan penuh
3. **resolusi input lebih besar** (`640 -> 768`)
4. **TTA** saat evaluasi model terbaik

## Dataset

Tetap memakai dataset yang sama:

- `../miom_segmentation_project/data/yolo_seg/full/data.yaml`

## Eksperimen yang disiapkan

| ID | Model | Image size | Batch | Mask ratio | Early stopping | Augmentasi | Tujuan |
|---|---|---:|---:|---:|---|---|---|
| `y26s_lightaug_640_mr2_fullrun` | YOLO26s | 640 | 4 | 2 | nonaktif | ringan | tuning utama paling hemat |
| `y26s_nomosaic_640_mr2_fullrun` | YOLO26s | 640 | 4 | 2 | nonaktif | ringan tanpa mosaic | uji apakah mosaic mengganggu boundary |
| `y26s_lightaug_768_mr2_b2_fullrun` | YOLO26s | 768 | 2 | 2 | nonaktif | ringan | uji detail spasial lebih tinggi |

## Menjalankan satu eksperimen

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo26s_optimization
bash scripts/run_experiment.sh y26s_lightaug_640_mr2_fullrun 100
```

## Menjalankan semua validasi

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo26s_optimization
bash scripts/run_all_validation.sh 100
```

## Evaluasi TTA

Setelah model terbaik dipilih:

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo26s_optimization
../.venv/bin/python scripts/evaluate_tta.py \
  --model outputs/runs/segment/full_y26s_lightaug_640_mr2_fullrun_100e/weights/best.pt \
  --data ../miom_segmentation_project/data/yolo_seg/full/data.yaml \
  --split val \
  --imgsz 640 \
  --batch 4 \
  --device cpu \
  --project outputs/runs/segment_eval_tta \
  --name full_y26s_lightaug_640_mr2_fullrun_100e_val_tta \
  --output-csv outputs/reports/full_y26s_lightaug_640_mr2_fullrun_100e_val_tta.csv
```

## Ringkasan hasil

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo26s_optimization
../.venv/bin/python scripts/summarize_results.py
```

Output:
- `outputs/reports/experiment_summary.csv`
- `outputs/reports/experiment_summary.md`

## Catatan

- test **jangan** dijalankan untuk semua eksperimen
- gunakan test hanya untuk kandidat terbaik akhir
- audit label/data tetap sangat disarankan karena sering memberi dampak terbesar

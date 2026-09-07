# YOLO Architecture Upgrade V2

Folder ini khusus untuk eksperimen lanjutan yang tetap fokus pada **YOLO saja** tanpa menambah preprocessing baru.

## Tujuan

Mendorong performa segmentasi lebih tinggi melalui kombinasi:

1. **kapasitas model lebih besar** (`s -> m`)
2. **resolusi input lebih tinggi** (`640 -> 768`)
3. **resolusi mask lebih detail** (`mask_ratio 2 -> 1`)
4. **full run tanpa early stopping** (`patience=0`)

## Dataset

Tetap memakai dataset yang sama:

- `../miom_segmentation_project/data/yolo_seg/full/data.yaml`

## Eksperimen yang disiapkan

| ID | Model | Image size | Batch | Mask ratio | Patience | Tujuan |
|---|---|---:|---:|---:|---:|---|
| `y26s_768_mr1_fullrun` | YOLO26s | 768 | 2 | 1 | 0 | uji detail mask lebih rapat |
| `y26m_640_mr2_fullrun` | YOLO26m | 2 | 640 | 2 | 0 | uji kapasitas model lebih besar |
| `y26m_768_mr1_fullrun` | YOLO26m | 768 | 2 | 1 | 0 | kombinasi paling agresif |
| `y26s_best_continue_768_mr1` | best YOLO26s lama | 768 | 2 | 1 | 0 | fine-tune lanjut dari model terbaik |

## Menjalankan satu eksperimen

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo_architecture_v2
bash scripts/run_experiment.sh y26s_768_mr1_fullrun 100
```

## Menjalankan semua validasi

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo_architecture_v2
bash scripts/run_all_validation.sh 100
```

## Ringkasan hasil

```bash
cd /home/nonumbre/dataset/miom_segmentation_yolo_architecture_v2
../.venv/bin/python scripts/summarize_results.py
```

Output:
- `outputs/reports/experiment_summary.csv`
- `outputs/reports/experiment_summary.md`

## Catatan

- eksperimen ini **tidak menambah preprocessing baru**
- fokus hanya pada **arsitektur/kapasitas/resolusi/training schedule YOLO**
- test tetap dijalankan hanya untuk kandidat akhir terbaik

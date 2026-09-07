# Struktur YOLO Upgrade untuk Segmentasi Miom

Folder ini dibuat khusus untuk eksperimen **perbaikan struktur/model YOLO** agar hasilnya bisa dibandingkan secara jelas dengan baseline lama, tanpa mengganggu folder `miom_segmentation_project`.

## Tujuan

Menguji apakah peningkatan berikut dapat memperbaiki segmentasi miom:

1. **kapasitas model**: `n` -> `s`
2. **resolusi input**: `416` -> `640`
3. **resolusi mask**: `mask_ratio=4` -> `mask_ratio=2`

## Dataset yang dipakai

Eksperimen ini memakai dataset yang sudah siap dari folder lama:

- `../miom_segmentation_project/data/yolo_seg/full/data.yaml`

Jadi folder baru ini fokus pada eksperimen model, bukan pembuatan dataset ulang.

## Daftar eksperimen

| ID | Model | Image size | Mask ratio | Tujuan |
|---|---|---:|---:|---|
| `baseline_yolo26n_416_mr4` | `yolo26n-seg.pt` | 416 | 4 | baseline lama |
| `improved_yolo26n_640_mr2` | `yolo26n-seg.pt` | 640 | 2 | uji pengaruh resolusi input + mask |
| `improved_yolo26s_640_mr2` | `yolo26s-seg.pt` | 640 | 2 | uji peningkatan kapasitas model |
| `compare_yolov8s_640_mr2` | `yolov8s-seg.pt` | 640 | 2 | pembanding arsitektur |

## Menjalankan satu eksperimen

Contoh validasi saja:

```bash
cd /home/nonumbre/dataset/miom_segmentation_structure_upgrade
bash scripts/run_experiment.sh improved_yolo26n_640_mr2 100
```

Contoh validasi + test akhir:

```bash
cd /home/nonumbre/dataset/miom_segmentation_structure_upgrade
RUN_TEST=1 bash scripts/run_experiment.sh improved_yolo26n_640_mr2 100
```

## Menjalankan seluruh eksperimen validasi

```bash
cd /home/nonumbre/dataset/miom_segmentation_structure_upgrade
bash scripts/run_all_validation.sh 100
```

## Ringkasan hasil

Setelah beberapa eksperimen selesai:

```bash
cd /home/nonumbre/dataset/miom_segmentation_structure_upgrade
../.venv/bin/python scripts/summarize_results.py
```

Output ringkasan akan dibuat di:

- `outputs/reports/experiment_summary.csv`
- `outputs/reports/experiment_summary.md`

## Struktur folder

```text
miom_segmentation_structure_upgrade/
├── README.md
├── scripts/
│   ├── run_experiment.sh
│   ├── run_all_validation.sh
│   └── summarize_results.py
└── outputs/
    ├── logs/
    ├── reports/
    └── runs/
```

## Catatan metodologi

Agar bukti hasil jelas:

- semua eksperimen memakai dataset yang sama
- split train/val/test tetap sama
- perbandingan dilakukan terutama pada:
  - mask mAP50-95 (all)
  - mask mAP50-95 kelas `miom`
  - precision/recall mask
- test hanya dijalankan setelah eksperimen final dipilih

Draft pembahasan dibuat **setelah hasil akhir terkumpul**.

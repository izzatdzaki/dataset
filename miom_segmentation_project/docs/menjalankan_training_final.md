# Menjalankan Training dan Evaluasi Final

Gunakan `scripts/run_training_and_test.sh` untuk menjalankan tiga tahap secara
otomatis:

```text
training → validation best.pt → test best.pt
```

Seluruh hasil disimpan di dalam `outputs/`.

## YOLOv8, 100 epoch

```bash
bash scripts/run_training_and_test.sh yolov8 100
```

## YOLO26, 100 epoch

```bash
bash scripts/run_training_and_test.sh yolo26 100
```

Argumen pertama hanya menerima `yolov8` atau `yolo26`. Argumen kedua adalah
epoch maksimum.

## Konfigurasi default

| Parameter | Nilai |
|---|---|
| Scenario | `full` |
| Image size | 416 |
| Batch | 4 |
| Device | CPU |
| Workers | 4 |
| Patience | 20 |

Early stopping dapat menghentikan training sebelum epoch maksimum apabila
validation tidak membaik selama 20 epoch.

## Mengubah konfigurasi

Konfigurasi dapat diubah melalui environment variable:

```bash
DEVICE=cpu BATCH=2 WORKERS=2 PATIENCE=30 \
  bash scripts/run_training_and_test.sh yolov8 100
```

Environment variable yang tersedia:

- `DEVICE`
- `BATCH`
- `WORKERS`
- `IMGSZ`
- `PATIENCE`
- `SCENARIO`

## Lokasi hasil

Contoh YOLOv8 100 epoch:

```text
outputs/
├── runs/
│   ├── segment/full_miom_fetal_yolov8_seg_final_100e/
│   │   └── weights/best.pt
│   └── segment_eval/
│       ├── yolov8_final_100e_val/
│       └── yolov8_final_100e_test/
├── reports/
│   ├── yolov8_final_100e_val.csv
│   └── yolov8_final_100e_test.csv
└── logs/
    └── full_miom_fetal_yolov8_seg_final_100e.log
```

Script akan berhenti jika folder training dengan nama yang sama sudah ada.
Perilaku ini mencegah hasil lama tertimpa atau evaluasi membaca run yang salah.

## Catatan penggunaan test set

Test set hanya boleh dijalankan setelah konfigurasi model final ditetapkan.
Jangan memilih hyperparameter berdasarkan hasil test. Jika masih melakukan
eksperimen konfigurasi, jalankan training dan validation terlebih dahulu.

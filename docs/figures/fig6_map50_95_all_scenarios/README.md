# Fig. 6 - Kurva Training mAP50-95 Semua Skenario

Folder ini berisi aset gambar untuk kebutuhan `Fig. 6` atau `Fig. 7` pada naskah.

## File Utama

- `fig6_map50_95_all_scenarios.png` : grafik nilai `mAP50-95` terhadap epoch untuk seluruh skenario eksperimen

## Caption yang Disarankan

```text
Fig. 6. Grafik nilai mAP50-95 terhadap epoch untuk seluruh skenario eksperimen selama proses training.
```

## Skenario yang Digunakan

- `baseline` : `baseline_miom_fetal_cpu_100e`
- `lee` : `lee_miom_fetal_cpu_100e`
- `bilateral` : `bilateral_miom_fetal_cpu_100e`
- `closing` : `closing_miom_fetal_cpu_100e`
- `lee_bilateral` : `lee_bilateral_miom_fetal_cpu_100e`
- `full` : `full_miom_fetal_cpu_100e-2`

## Sumber Data

Grafik dibuat dari file `results.csv` pada masing-masing folder run berikut:

- `/home/aran/dataset/runs/detect/runs_yolov8/baseline_miom_fetal_cpu_100e/results.csv`
- `/home/aran/dataset/runs/detect/runs_yolov8/lee_miom_fetal_cpu_100e/results.csv`
- `/home/aran/dataset/runs/detect/runs_yolov8/bilateral_miom_fetal_cpu_100e/results.csv`
- `/home/aran/dataset/runs/detect/runs_yolov8/closing_miom_fetal_cpu_100e/results.csv`
- `/home/aran/dataset/runs/detect/runs_yolov8/lee_bilateral_miom_fetal_cpu_100e/results.csv`
- `/home/aran/dataset/runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/results.csv`

## Catatan

- Grafik ini merupakan grafik gabungan baru yang disusun dari hasil training YOLOv8, bukan file bawaan tunggal dari salah satu run.
- Jika penomoran di naskah Anda saat ini menulis `Fig. 7. Fig. 3. ...`, sebaiknya diseragamkan karena kemungkinan itu hanya typo penomoran caption.

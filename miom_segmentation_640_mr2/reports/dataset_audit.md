# Audit Dataset Miom–Fetal 640 / Mask Ratio 2

## Pemeriksaan sumber

- Total citra: 249
- Total sumber unik: 87
- Leakage source key: 0
- Leakage SHA-256: 0
- Kelas akhir: `0 = miom`, `1 = fetal`

## Split berbasis sumber

| Split | Citra | Sumber unik |
|---|---:|---:|
| train | 174 | 61 |
| val | 38 | 13 |
| test | 37 | 13 |

## Skenario `baseline`

- Konfigurasi: `{"scenario": "baseline", "grayscale": true, "clahe_clip": null, "clahe_grid": null, "lee_window": null, "geometry_changed": false}`

| Split | Images | Labels | Polygons | Miom | Fetal |
|---|---:|---:|---:|---:|---:|
| train | 174 | 174 | 174 | 114 | 60 |
| val | 38 | 38 | 38 | 24 | 14 |
| test | 37 | 37 | 37 | 24 | 13 |

## Skenario `clahe`

- Konfigurasi: `{"scenario": "clahe", "grayscale": true, "clahe_clip": 2.0, "clahe_grid": 8, "lee_window": null, "geometry_changed": false}`

| Split | Images | Labels | Polygons | Miom | Fetal |
|---|---:|---:|---:|---:|---:|
| train | 174 | 174 | 174 | 114 | 60 |
| val | 38 | 38 | 38 | 24 | 14 |
| test | 37 | 37 | 37 | 24 | 13 |

## Skenario `clahe_lee`

- Konfigurasi: `{"scenario": "clahe_lee", "grayscale": true, "clahe_clip": 2.0, "clahe_grid": 8, "lee_window": 3, "geometry_changed": false}`

| Split | Images | Labels | Polygons | Miom | Fetal |
|---|---:|---:|---:|---:|---:|
| train | 174 | 174 | 174 | 114 | 60 |
| val | 38 | 38 | 38 | 24 | 14 |
| test | 37 | 37 | 37 | 24 | 13 |

## Status

Dataset lulus pemeriksaan pasangan image-label, kelas, koordinat polygon, source leakage, dan duplicate-file leakage.

Validation dan test tidak menerima augmentasi acak. Augmentasi training dijalankan secara online oleh Ultralytics.

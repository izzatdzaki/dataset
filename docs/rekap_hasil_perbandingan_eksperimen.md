# Rekap Hasil Perbandingan Eksperimen

Dokumen ini merangkum hasil training YOLOv8 untuk skenario utama `full` dan skenario pembanding `baseline`, `lee`, `bilateral`, `closing`, serta `lee_bilateral`.

## Konfigurasi Umum

Seluruh eksperimen menggunakan konfigurasi dasar berikut:

- model: `yolov8n.pt`
- image size: `416`
- batch size: `4`
- device: `cpu`
- total dataset: `249` image
- pembagian dataset: `173` train, `37` val, `39` test
- kelas: `miom` dan `fetal`
- distribusi kelas: `162` image `miom` dan `87` image `fetal`
- metrik utama: `Precision`, `Recall`, `mAP50`, dan `mAP50-95`

Seluruh skenario eksperimen menggunakan jumlah dataset yang sama; perbedaannya hanya pada pipeline preprocessing yang diterapkan ke image.

## Skenario Eksperimen

| Skenario | Pipeline |
|---|---|
| `baseline` | YOLOv8 tanpa preprocessing tambahan |
| `lee` | Lee filter + YOLOv8 |
| `bilateral` | Bilateral filter + YOLOv8 |
| `closing` | Morphological closing + YOLOv8 |
| `lee_bilateral` | Lee filter + bilateral filter + YOLOv8 |
| `full` | Lee filter + bilateral filter + morphological closing + YOLOv8 |

## Hasil Akhir Training

Tabel berikut menggunakan metrik pada epoch terakhir masing-masing run.

| Peringkat | Skenario | Epoch Akhir | Precision | Recall | mAP50 | mAP50-95 |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `full` | 100 | 0.9769 | 0.9806 | 0.9934 | **0.8575** |
| 2 | `lee` | 100 | **0.9929** | 0.9978 | **0.9950** | 0.8370 |
| 3 | `baseline` | 100 | 0.9588 | **0.9979** | 0.9934 | 0.8360 |
| 4 | `lee_bilateral` | 100 | 0.9762 | 0.9838 | 0.9942 | 0.8333 |
| 5 | `closing` | 77 | 0.9909 | 0.9792 | 0.9942 | 0.8158 |
| 6 | `bilateral` | 100 | 0.9764 | 0.9795 | 0.9942 | 0.8083 |

## Hasil Terbaik Selama Training

Tabel berikut menggunakan epoch terbaik berdasarkan nilai `mAP50-95`.

| Peringkat | Skenario | Epoch Terbaik | mAP50 Terbaik | mAP50-95 Terbaik |
|---:|---|---:|---:|---:|
| 1 | `full` | 96 | 0.9934 | **0.8645** |
| 2 | `lee_bilateral` | 86 | 0.9942 | 0.8518 |
| 3 | `lee` | 93 | 0.9950 | 0.8483 |
| 4 | `baseline` | 92 | 0.9950 | 0.8448 |
| 5 | `bilateral` | 89 | 0.9942 | 0.8371 |
| 6 | `closing` | 57 | 0.9950 | 0.8246 |

## Analisis Perbandingan

Berdasarkan metrik akhir, skenario `full` memberikan performa terbaik dengan nilai `mAP50-95` sebesar **0.8575**. Jika menggunakan performa terbaik selama training, skenario `full` juga tetap menjadi yang terbaik dengan `mAP50-95` sebesar **0.8645** pada epoch 96.

Nilai `mAP50` pada semua skenario sudah sangat tinggi, yaitu sekitar `0.9934` sampai `0.9950`. Artinya, model pada semua skenario sudah mampu mendeteksi objek dengan baik pada ambang IoU 0.50. Karena nilai `mAP50` antar skenario sangat berdekatan, metrik yang lebih penting untuk membedakan kualitas model adalah `mAP50-95`.

Metrik `mAP50-95` lebih ketat karena menghitung rata-rata performa dari IoU 0.50 sampai 0.95. Nilai ini lebih mencerminkan ketepatan lokasi bounding box. Pada metrik ini, skenario `full` lebih unggul dibandingkan seluruh pembanding.

Dibandingkan `baseline`, skenario `full` memberikan peningkatan:

```text
mAP50-95 akhir   = 0.8575 - 0.8360 = 0.0215
mAP50-95 terbaik = 0.8645 - 0.8448 = 0.0197
```

Dengan demikian, pipeline preprocessing penuh meningkatkan performa lokalisasi objek sekitar **1.97 sampai 2.15 poin persentase** dibandingkan YOLOv8 tanpa preprocessing tambahan.

## Gambar Pendukung

Catatan: pada draft awal, `Fig. 3`, `Fig. 5`, dan `Fig. 7` berfungsi sebagai baris caption untuk gambar pada `Fig. 2`, `Fig. 4`, dan `Fig. 6`. Pada dokumen markdown ini, penulisan disederhanakan menjadi satu entri per gambar agar lebih rapi.

### Fig. 2

![Fig. 2. Perbandingan citra ultrasonografi pada tiap tahap preprocessing.](figures/fig2_preprocessing_miom10/fig2_preprocessing_composite.png)

*Fig. 2. Perbandingan citra ultrasonografi pada tiap tahap preprocessing: (a) citra asli, (b) setelah Lee filter, (c) setelah Bilateral filter, (d) setelah Morphological closing.*

### Fig. 4

![Fig. 4. Perbandingan contoh hasil deteksi bounding box fibroid pada citra ultrasonografi.](figures/fig4_detection_baseline_vs_full/fig4_baseline_vs_full_composite.png)

*Fig. 4. Perbandingan contoh hasil deteksi bounding box fibroid pada citra ultrasonografi: (a) skenario baseline dan (b) skenario full.*

### Fig. 6

![Fig. 6. Grafik nilai mAP50-95 terhadap epoch untuk seluruh skenario eksperimen.](figures/fig6_map50_95_all_scenarios/fig6_map50_95_all_scenarios.png)

*Fig. 6. Grafik nilai mAP50-95 terhadap epoch untuk seluruh skenario eksperimen selama proses training.*

## Kesimpulan

Eksperimen menunjukkan bahwa integrasi `Lee filter`, `bilateral filter`, dan `morphological closing` pada skenario `full` memberikan hasil terbaik untuk deteksi objek pada dataset ini. Meskipun `baseline` sudah memiliki performa tinggi, pipeline `full` tetap menghasilkan peningkatan pada `mAP50-95`, sehingga dapat disimpulkan bahwa kombinasi preprocessing penuh membantu meningkatkan presisi lokalisasi bounding box.

Kesimpulan utama:

- `full` adalah skenario terbaik berdasarkan `mAP50-95`.
- `lee` menghasilkan precision tertinggi pada epoch akhir.
- `baseline` menghasilkan recall tertinggi pada epoch akhir.
- `mAP50` semua skenario sangat tinggi dan perbedaannya kecil.
- `mAP50-95` menjadi metrik pembeda utama karena lebih ketat terhadap kualitas bounding box.

## Lokasi Hasil

File hasil training berada di:

```text
/home/aran/dataset/runs/detect/runs_yolov8/
```

Run yang digunakan untuk rekap:

```text
full_miom_fetal_cpu_100e-2
baseline_miom_fetal_cpu_100e
lee_miom_fetal_cpu_100e
bilateral_miom_fetal_cpu_100e
closing_miom_fetal_cpu_100e
lee_bilateral_miom_fetal_cpu_100e
```

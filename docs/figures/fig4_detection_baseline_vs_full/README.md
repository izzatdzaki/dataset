# Fig. 4 - Perbandingan Hasil Deteksi YOLOv8

Folder ini berisi salinan gambar untuk kebutuhan ilustrasi `Fig. 4` atau `Fig. 5` pada naskah.

## File Utama

- `fig4_baseline_vs_full_composite.png` : gambar komposit 1x2 siap pakai dengan label `(a) Baseline` dan `(b) Full`

## Susunan Gambar

- `(a)` `a_baseline_val_batch1_pred.jpg` : hasil deteksi YOLOv8 pada skenario `baseline`
- `(b)` `b_full_val_batch1_pred.jpg` : hasil deteksi YOLOv8 pada skenario `full`

## Caption yang Disarankan

```text
Fig. 4. Perbandingan contoh hasil deteksi bounding box fibroid pada citra ultrasonografi:
(a) skenario baseline dan (b) skenario full.
```

## Keterangan Sampel

- sumber output: file prediksi `val_batch1_pred.jpg`
- run baseline: `baseline_miom_fetal_cpu_100e`
- run full: `full_miom_fetal_cpu_100e-2`
- isi batch mencakup contoh kelas `miom` dan `fetal`
- panel ini dipilih karena memuat contoh deteksi `miom/fibroid` yang dapat dibandingkan antara baseline dan full

## Sumber File Asli

- baseline: `/home/aran/dataset/runs/detect/runs_yolov8/baseline_miom_fetal_cpu_100e/val_batch1_pred.jpg`
- full: `/home/aran/dataset/runs/detect/runs_yolov8/full_miom_fetal_cpu_100e-2/val_batch1_pred.jpg`

# Perbandingan YOLOv8-Seg dan YOLO26-Seg

## Model

Perbandingan dilakukan pada task yang sama:

- `yolov8n-seg.pt`
- `yolo26n-seg.pt`

Keduanya menggunakan dataset, split, preprocessing, epoch, ukuran input, batch,
seed, device, dan confidence threshold yang sama.

## Metrik akurasi

- mask precision
- mask recall
- mask mAP50
- mask mAP50-95
- metrik khusus kelas `miom`

## Metrik latency

`scripts/benchmark_latency.py` mencatat:

- mean latency end-to-end;
- median latency;
- standard deviation;
- P90 dan P95 latency;
- FPS yang dihitung dari mean latency;
- rata-rata preprocessing, inference, dan postprocessing;
- jumlah parameter;
- ukuran file model.

Model loading dan warmup tidak dimasukkan dalam latency. Benchmark memakai
batch 1 karena targetnya adalah waktu respons satu citra USG.

## Perintah benchmark

Jalankan setelah kedua model selesai dilatih:

```bash
python scripts/benchmark_latency.py \
  --model YOLOv8=outputs/runs/segment/full_miom_fetal_seg_pilot/weights/best.pt \
  --model YOLO26=outputs/runs/segment/full_miom_fetal_yolo26_seg_pilot/weights/best.pt \
  --source data/yolo_seg/full/images/test \
  --imgsz 416 \
  --device cpu \
  --threads 1 \
  --warmup-runs 5 \
  --repeat 3 \
  --output-summary-csv outputs/reports/latency_comparison.csv \
  --output-raw-csv outputs/reports/latency_per_image.csv
```

Dengan 38 gambar dan tiga pengulangan, setiap model memiliki 114 pengukuran
latency setelah lima warmup.

## Aturan perbandingan

- Jalankan kedua model dalam satu perintah benchmark.
- Gunakan komputer yang sama dan tutup aplikasi berat lainnya.
- Jangan membandingkan latency CPU satu model dengan latency GPU model lain.
- Jangan memasukkan waktu download atau model loading.
- Laporkan mean, median, dan P95; jangan hanya satu kali inferensi.
- Catat CPU/GPU, RAM, versi Python, PyTorch, Ultralytics, dan sistem operasi.
- Gunakan file model native `.pt` untuk keduanya. Benchmark ONNX harus menjadi
  eksperimen terpisah.

## Interpretasi

Model terbaik tidak harus memiliki latency paling rendah. Kesimpulan sebaiknya
mempertimbangkan trade-off:

```text
akurasi mask miom ↔ latency ↔ ukuran model
```

Jika YOLO26 lebih akurat tetapi sedikit lebih lambat, hasil tersebut dapat tetap
lebih baik untuk pengukuran miom. Jika akurasinya setara, model dengan latency
dan ukuran lebih kecil lebih menarik untuk implementasi.

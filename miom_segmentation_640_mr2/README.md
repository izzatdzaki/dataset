# Pipeline Segmentasi Miom–Fetal 640 / Mask Ratio 2

Folder ini merupakan pipeline mandiri yang dibangun dari salinan
`/home/aran/dataset/fix.v4i.coco`.

## Prinsip

- Master COCO di `data/source_coco` tidak diubah.
- Kategori COCO ganda `miom` digabung menjadi satu kelas.
- Semua varian `.rf.<hash>` dari satu sumber ditempatkan pada split yang sama.
- Split menggunakan rasio 70/15/15 dan seed 42.
- Validation dan test tidak menerima augmentasi acak.
- Augmentasi train dijalankan secara online.
- Training final menggunakan `imgsz=640` dan `mask_ratio=2`.
- Training bersih dimulai dari `models/pretrained/yolov8n-seg.pt`, bukan
  `best.pt` lama.

## Preprocessing

Tiga skenario disediakan:

1. `baseline`: grayscale saja.
2. `clahe`: grayscale dan CLAHE ringan (`clipLimit=2`, grid 8×8).
3. `clahe_lee`: Lee 3×3 lalu CLAHE ringan.

CLAHE adalah kandidat utama, tetapi ketiga skenario harus dibandingkan pada
validation dengan konfigurasi identik.

## Menyiapkan dataset

```bash
cd /home/aran/dataset/miom_segmentation_640_mr2
scripts/prepare_pipeline.sh
```

Perintah ini membuat:

- COCO hasil normalisasi;
- split COCO berbasis sumber;
- tiga skenario preprocessing;
- tiga dataset YOLO segmentation;
- manifest split dan laporan audit;
- preview perbandingan preprocessing.

Pipeline menolak menimpa output yang sudah ada.

## Pilot preprocessing

Jalankan setiap skenario dengan epoch pendek:

```bash
SCENARIO=baseline EPOCHS=15 MODEL_TAG=yolov8n_pilot scripts/run_training.sh
SCENARIO=clahe EPOCHS=15 MODEL_TAG=yolov8n_pilot scripts/run_training.sh
SCENARIO=clahe_lee EPOCHS=15 MODEL_TAG=yolov8n_pilot scripts/run_training.sh
```

Pilih skenario berdasarkan mask mAP50-95, Dice/IoU, dan pemeriksaan visual.
Jangan menjalankan test ketika masih memilih preprocessing.

## Training final

Contoh setelah CLAHE terpilih:

```bash
SCENARIO=clahe EPOCHS=100 MODEL_TAG=yolov8n_final scripts/run_training.sh
```

Secara default `RUN_TEST=0`. Setelah seluruh konfigurasi dikunci, evaluasi test
boleh dilakukan satu kali dengan run baru/fasilitas evaluasi yang sesuai.

## Model lama

`models/reference/best_640_lama.pt` disimpan hanya sebagai referensi.
`models/pretrained/yolov8n-seg.pt` adalah bobot resmi yang digunakan sebagai
initialization. Model lama tidak digunakan sebagai initialization karena split
bersih yang baru dapat mengubah peran sebuah sumber dari train menjadi
validation atau test.

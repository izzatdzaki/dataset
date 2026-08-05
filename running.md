 Buka terminal, lalu masuk ke folder proyek:

  cd /home/aran/dataset/miom_segmentation_project

  Aktifkan virtual environment:

  source ../.venv/bin/activate

  Jalankan pilot training skenario full selama 10 epoch:

  python scripts/train_yolov8_seg.py \
    --data data/yolo_seg/full/data.yaml \
    --model yolov8n-seg.pt \
    --epochs 10 \
    --imgsz 416 \
    --batch 4 \
    --device cpu \
    --workers 4 \
    --scenario full \
    --name miom_fetal_seg_pilot

  Pada eksekusi pertama, Ultralytics mungkin mengunduh yolov8n-seg.pt. Jangan tutup terminal selama training.

  Hasilnya akan tersimpan di:

  runs/segment/full_miom_fetal_seg_pilot/

  Model terbaik berada di:

  runs/segment/full_miom_fetal_seg_pilot/weights/best.pt

  Setelah training selesai, ukur mask hasil prediksinya dengan:

  python scripts/measure_masks.py \
    --model runs/segment/full_miom_fetal_seg_pilot/weights/best.pt \
    --source data/yolo_seg/full/images/test \
    --target-class miom \
    --unique-source-only \
    --output-csv reports/miom_prediction_measurements_pilot.csv \
    --save-preview-dir reports/miom_prediction_preview_pilot

  Hasil ukuran akan tersedia di:

  reports/miom_prediction_measurements_pilot.csv

  Preview mask dan ukuran akan berada di:

  reports/miom_prediction_preview_pilot/
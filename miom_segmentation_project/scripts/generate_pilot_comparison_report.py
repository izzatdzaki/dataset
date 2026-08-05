from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
REPORTS = OUTPUT_ROOT / "reports"
RUNS = OUTPUT_ROOT / "runs" / "segment"


def read_metrics(path: Path) -> dict[str, dict[str, float]]:
    return {
        row["class_name"]: {
            "p": float(row["mask_precision"]),
            "r": float(row["mask_recall"]),
            "map50": float(row["mask_map50"]),
            "map": float(row["mask_map50_95"]),
        }
        for row in csv.DictReader(path.open())
    }


def read_latency() -> dict[str, dict]:
    numeric = {
        "imgsz",
        "threads",
        "warmup_runs",
        "repeat",
        "images",
        "measurements",
        "parameters",
        "model_size_mb",
        "latency_mean_ms",
        "latency_median_ms",
        "latency_std_ms",
        "latency_p90_ms",
        "latency_p95_ms",
        "latency_max_ms",
        "fps_from_mean_latency",
        "inference_mean_ms",
        "postprocess_mean_ms",
    }
    output = {}
    for row in csv.DictReader((REPORTS / "latency_comparison.csv").open()):
        output[row["model_label"]] = {
            key: float(value) if key in numeric and value else value
            for key, value in row.items()
        }
    return output


def best_epoch(run_name: str) -> tuple[int, float]:
    rows = list(csv.DictReader((RUNS / run_name / "results.csv").open()))
    key = next(column for column in rows[0] if "mAP50-95(M)" in column)
    best = max(rows, key=lambda row: float(row[key]))
    return int(float(best["epoch"])), float(best[key])


def plot_accuracy(y8, y26, path: Path) -> None:
    labels = ["Precision", "Recall", "mAP50", "mAP50-95"]
    keys = ["p", "r", "map50", "map"]
    x = np.arange(4)
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    left = ax.bar(
        x - width / 2,
        [y8["miom"][key] for key in keys],
        width,
        label="YOLOv8n-Seg",
        color="#2563eb",
    )
    right = ax.bar(
        x + width / 2,
        [y26["miom"][key] for key in keys],
        width,
        label="YOLO26n-Seg",
        color="#f59e0b",
    )
    ax.set(title="Metrik Mask Kelas Miom — Validation", ylabel="Nilai", ylim=(0, 1.08))
    ax.set_xticks(x, labels)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    ax.bar_label(left, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(right, fmt="%.3f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_latency(latency, path: Path) -> None:
    labels = ["Mean", "Median", "P90", "P95"]
    keys = [
        "latency_mean_ms",
        "latency_median_ms",
        "latency_p90_ms",
        "latency_p95_ms",
    ]
    x = np.arange(4)
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    left = ax.bar(
        x - width / 2,
        [latency["YOLOv8"][key] for key in keys],
        width,
        label="YOLOv8n-Seg",
        color="#2563eb",
    )
    right = ax.bar(
        x + width / 2,
        [latency["YOLO26"][key] for key in keys],
        width,
        label="YOLO26n-Seg",
        color="#f59e0b",
    )
    ax.set(
        title="Latency End-to-End pada CPU",
        ylabel="Milidetik per gambar",
    )
    ax.set_xticks(x, labels)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()
    ax.bar_label(left, fmt="%.1f", padding=3, fontsize=8)
    ax.bar_label(right, fmt="%.1f", padding=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def metrics_table(y8, y26) -> str:
    rows = []
    for model, values in (("YOLOv8n-Seg", y8), ("YOLO26n-Seg", y26)):
        for class_name in ("miom", "fetal", "all"):
            item = values[class_name]
            rows.append(
                f"| {model} | {class_name} | {item['p']:.4f} | "
                f"{item['r']:.4f} | {item['map50']:.4f} | {item['map']:.4f} |"
            )
    return "\n".join(rows)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    y8 = read_metrics(REPORTS / "yolov8_pilot_val.csv")
    y26 = read_metrics(REPORTS / "yolo26_pilot_val.csv")
    latency = read_latency()
    y8_epoch, y8_best = best_epoch("full_miom_fetal_seg_pilot")
    y26_epoch, y26_best = best_epoch("full_miom_fetal_yolo26_seg_pilot")
    v8 = latency["YOLOv8"]
    v26 = latency["YOLO26"]

    plot_accuracy(y8, y26, REPORTS / "pilot_accuracy_comparison.png")
    plot_latency(latency, REPORTS / "pilot_latency_comparison.png")

    map_delta = y8["miom"]["map"] - y26["miom"]["map"]
    parameter_reduction = (v8["parameters"] - v26["parameters"]) / v8["parameters"] * 100
    size_reduction = (v8["model_size_mb"] - v26["model_size_mb"]) / v8["model_size_mb"] * 100
    median_gain = (v26["latency_median_ms"] - v8["latency_median_ms"]) / v26["latency_median_ms"] * 100
    p95_gain = (v8["latency_p95_ms"] - v26["latency_p95_ms"]) / v8["latency_p95_ms"] * 100

    report = f"""# Laporan Pilot Perbandingan YOLOv8n-Seg dan YOLO26n-Seg

## Status

Laporan dibuat pada {date.today().isoformat()} dari artefak aktual proyek. Hasil
ini merupakan **pilot 10 epoch**, bukan kesimpulan final penelitian.

## 1. Tujuan

Membandingkan akurasi mask miom, latency CPU, dan kompleksitas YOLOv8n-Seg
dengan YOLO26n-Seg pada instance segmentation citra ultrasonografi.

## 2. Dataset

| Split | Citra | Sumber unik | Miom | Fetal |
|---|---:|---:|---:|---:|
| Train | 174 | 61 | 114 | 60 |
| Validation | 37 | 13 | 24 | 13 |
| Test | 38 | 13 | 24 | 14 |

Dataset dibagi berdasarkan sumber sebelum suffix augmentasi. Audit `source_key`
dan SHA-256 tidak menemukan kebocoran antar-split.

## 3. Konfigurasi

| Parameter | Nilai |
|---|---|
| Model | `yolov8n-seg.pt`, `yolo26n-seg.pt` |
| Task | Instance segmentation |
| Preprocessing | Lee + bilateral + morphological closing |
| Epoch | 10 |
| Image size | 416 |
| Batch | 4 |
| Device | CPU |
| Optimizer | AdamW otomatis |
| Seed | 42 |
| Kelas | miom, fetal |

## 4. Akurasi validation

| Model | Kelas | Mask Precision | Mask Recall | Mask mAP50 | Mask mAP50-95 |
|---|---|---:|---:|---:|---:|
{metrics_table(y8, y26)}

![Grafik akurasi](pilot_accuracy_comparison.png)

YOLOv8n-Seg menghasilkan mask mAP50-95 miom **{y8['miom']['map']:.4f}**,
sedangkan YOLO26n-Seg menghasilkan **{y26['miom']['map']:.4f}**. YOLOv8 unggul
**{map_delta:.4f}** atau **{map_delta * 100:.2f} poin persentase**.

## 5. Perkembangan training

| Model | Epoch terbaik | Mask mAP50-95 terbaik (all) |
|---|---:|---:|
| YOLOv8n-Seg | {y8_epoch} | {y8_best:.4f} |
| YOLO26n-Seg | {y26_epoch} | {y26_best:.4f} |

Keduanya mencapai hasil terbaik pada epoch terakhir. Ini menunjukkan training
10 epoch belum cukup untuk menyimpulkan konvergensi, terutama bagi YOLO26.

## 6. Metode latency

Benchmark memakai batch 1, {int(v8['images'])} gambar test, tiga pengulangan,
lima warmup, input {int(v8['imgsz'])}, CPU satu thread, dan total
{int(v8['measurements'])} pengukuran per model. Model loading dan warmup tidak
dimasukkan ke latency.

Lingkungan: Python {v8['python_version']}, Ultralytics
{v8['ultralytics_version']}, PyTorch {v8['torch_version']}, platform
`{v8['platform']}`.

## 7. Hasil latency

| Metrik | YOLOv8n-Seg | YOLO26n-Seg |
|---|---:|---:|
| Mean (ms) | {v8['latency_mean_ms']:.3f} | {v26['latency_mean_ms']:.3f} |
| Median (ms) | {v8['latency_median_ms']:.3f} | {v26['latency_median_ms']:.3f} |
| Standard deviation (ms) | {v8['latency_std_ms']:.3f} | {v26['latency_std_ms']:.3f} |
| P90 (ms) | {v8['latency_p90_ms']:.3f} | {v26['latency_p90_ms']:.3f} |
| P95 (ms) | {v8['latency_p95_ms']:.3f} | {v26['latency_p95_ms']:.3f} |
| Maximum (ms) | {v8['latency_max_ms']:.3f} | {v26['latency_max_ms']:.3f} |
| FPS | {v8['fps_from_mean_latency']:.2f} | {v26['fps_from_mean_latency']:.2f} |
| Internal inference (ms) | {v8['inference_mean_ms']:.3f} | {v26['inference_mean_ms']:.3f} |
| Postprocess (ms) | {v8['postprocess_mean_ms']:.3f} | {v26['postprocess_mean_ms']:.3f} |

![Grafik latency](pilot_latency_comparison.png)

Median YOLOv8 sekitar **{median_gain:.2f}% lebih rendah**. YOLO26 memiliki P95
sekitar **{p95_gain:.2f}% lebih rendah** dan variasi latency lebih kecil. Maximum
YOLOv8 sebesar {v8['latency_max_ms']:.1f} ms menunjukkan outlier sistem, sehingga
median dan P95 harus dilaporkan bersama mean.

## 8. Kompleksitas

| Model | Parameter | Ukuran model |
|---|---:|---:|
| YOLOv8n-Seg | {int(v8['parameters']):,} | {v8['model_size_mb']:.3f} MB |
| YOLO26n-Seg | {int(v26['parameters']):,} | {v26['model_size_mb']:.3f} MB |

YOLO26 memiliki **{parameter_reduction:.2f}% lebih sedikit parameter** dan
ukuran file **{size_reduction:.2f}% lebih kecil**.

## 9. Pembahasan

YOLOv8n-Seg memberikan akurasi segmentasi miom yang jauh lebih tinggi serta
latency tipikal lebih rendah. YOLO26n-Seg lebih ringkas dan P95 latency lebih
baik, tetapi setelah 10 epoch akurasi mask-nya belum menyamai YOLOv8n-Seg.

Hasil belum membuktikan YOLOv8 selalu lebih unggul. Validation hanya memiliki
37 citra dari 13 sumber, eksperimen memakai satu seed, kedua model masih membaik
pada epoch ke-10, dan benchmark dijalankan pada CPU dalam WSL2.

## 10. Keterbatasan

1. Training hanya 10 epoch dan satu seed.
2. Akurasi baru dilaporkan dari validation set.
3. Benchmark latency hanya tiga pengulangan dan memiliki outlier YOLOv8.
4. Error ukuran mask terhadap ground truth belum dihitung.
5. Pixel spacing tidak tersedia, sehingga ukuran fisik belum dapat dilaporkan.

## 11. Kesimpulan sementara

Pada pilot ini, **YOLOv8n-Seg adalah model terbaik untuk akurasi segmentasi
miom**, dengan mask mAP50-95 {y8['miom']['map']:.4f} versus
{y26['miom']['map']:.4f}. YOLOv8 juga mempunyai median latency lebih rendah.
YOLO26 unggul dalam jumlah parameter, ukuran file, dan P95 latency.

## 12. Rekomendasi final

1. Latih kedua model 50–100 epoch dengan konfigurasi sama.
2. Gunakan minimal tiga seed dan laporkan mean ± standard deviation.
3. Pilih model menggunakan validation set.
4. Evaluasi test set hanya setelah konfigurasi final ditetapkan.
5. Ulangi latency dengan 10 warmup dan 10 pengulangan.
6. Tambahkan MAE luas, sumbu panjang, dan sumbu pendek terhadap ground truth.

## 13. Artefak

- `outputs/reports/yolov8_pilot_val.csv`
- `outputs/reports/yolo26_pilot_val.csv`
- `outputs/reports/latency_comparison.csv`
- `outputs/runs/segment/full_miom_fetal_seg_pilot/weights/best.pt`
- `outputs/runs/segment/full_miom_fetal_yolo26_seg_pilot/weights/best.pt`
"""
    output = REPORTS / "laporan_perbandingan_yolov8_yolo26_pilot.md"
    output.write_text(report)
    print(f"Laporan        : {output.resolve()}")
    print(f"Grafik akurasi : {(REPORTS / 'pilot_accuracy_comparison.png').resolve()}")
    print(f"Grafik latency : {(REPORTS / 'pilot_latency_comparison.png').resolve()}")


if __name__ == "__main__":
    main()

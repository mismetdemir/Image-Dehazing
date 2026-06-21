from __future__ import annotations
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np


def save_metric_graphs(image_name: str, metrics_by_method: Dict[str, Dict[str, float]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list(metrics_by_method.keys())
    mse_vals = [metrics_by_method[m]["MSE_vs_Input"] for m in methods]
    psnr_vals = [metrics_by_method[m]["PSNR_vs_Input"] for m in methods]

    plt.figure(figsize=(10, 5.625))
    plt.bar(methods, mse_vals)
    plt.title(f"MSE Comparison - {image_name}")
    plt.ylabel("MSE (vs Input Hazy Image)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_dir / f"{image_name}_mse_graph.png", dpi=180)
    plt.close()

    plt.figure(figsize=(10, 5.625))
    plt.bar(methods, psnr_vals)
    plt.title(f"PSNR Comparison - {image_name}")
    plt.ylabel("PSNR (dB, vs Input Hazy Image)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_dir / f"{image_name}_psnr_graph.png", dpi=180)
    plt.close()

def save_summary_table(metrics_all_images: Dict[str, Dict[str, Dict[str, float]]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    metric_names = ["MSE_vs_Input", "PSNR_vs_Input", "Entropy", "LaplacianVar"]
    methods = sorted({method for img in metrics_all_images.values() for method in img.keys()})

    averages = {method: {metric: [] for metric in metric_names} for method in methods}
    for _, by_method in metrics_all_images.items():
        for method, metric_dict in by_method.items():
            for metric in metric_names:
                averages[method][metric].append(metric_dict[metric])

    x = np.arange(len(methods))
    width = 0.18

    plt.figure(figsize=(12, 6.75))
    for idx, metric in enumerate(metric_names):
        vals = [np.mean(averages[m][metric]) if averages[m][metric] else 0 for m in methods]
        plt.bar(x + idx * width, vals, width=width, label=metric)

    plt.xticks(x + width * 1.5, methods, rotation=15)
    plt.title("Average Metrics Across All Images")
    plt.ylabel("Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "dataset_metric_summary.png", dpi=180)
    plt.close()

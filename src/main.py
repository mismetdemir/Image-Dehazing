from __future__ import annotations
from pathlib import Path
import csv
from methods.spatial_domain import dehaze_spatial, get_spatial_steps
from methods.frequency_domain import dehaze_frequency, get_frequency_steps
from methods.restoration import dehaze_restoration, get_restoration_steps
from utils.io_utils import ensure_dir, list_images, make_canvas, make_grid_canvas, read_image, save_image
from utils.metrics import calculate_metrics
from utils.plot_utils import save_metric_graphs, save_summary_table

######################### FILING #########################
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
METHOD_DIRS = {
    "spatial": OUTPUT_DIR / "spatial",
    "frequency": OUTPUT_DIR / "frequency",
    "restoration": OUTPUT_DIR / "restoration",
    "comparison": OUTPUT_DIR / "comparison",
    "graphs": OUTPUT_DIR / "graphs",
    "intermediate": OUTPUT_DIR / "intermediate"
}

def write_metrics_csv(all_metrics: dict, csv_path: Path) -> None:
    ensure_dir(csv_path.parent)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "method", "MSE_vs_Input", "PSNR_vs_Input", "Entropy", "LaplacianVar"])
        for image_name, methods in all_metrics.items():
            for method_name, metrics in methods.items():
                writer.writerow([
                    image_name,
                    method_name,
                    f"{metrics['MSE_vs_Input']:.4f}",
                    f"{metrics['PSNR_vs_Input']:.4f}",
                    f"{metrics['Entropy']:.4f}",
                    f"{metrics['LaplacianVar']:.4f}",
                ])

######################### PROCESSING #########################
def process_image(image_path: Path) -> dict:
    image_name = image_path.stem
    input_img = read_image(image_path)

    spatial_out = dehaze_spatial(input_img)
    frequency_out = dehaze_frequency(input_img)
    restoration_out = dehaze_restoration(input_img)

    save_image(METHOD_DIRS["spatial"] / f"{image_name}_spatial.png", spatial_out)
    save_image(METHOD_DIRS["frequency"] / f"{image_name}_frequency.png", frequency_out)
    save_image(METHOD_DIRS["restoration"] / f"{image_name}_restoration.png", restoration_out)

    comparison = make_canvas([
        ("Input", input_img),
        ("Spatial Domain", spatial_out),
        ("Frequency Domain", frequency_out),
        ("Restoration", restoration_out),
    ], cell_width=900, cell_height=550, gap=24)
    save_image(METHOD_DIRS["comparison"] / f"{image_name}_comparison.png", comparison)

    intermediate_panels = []
    intermediate_panels.extend(get_spatial_steps(input_img))
    intermediate_panels.extend(get_frequency_steps(input_img))
    intermediate_panels.extend(get_restoration_steps(input_img))

    spatial_intermediate = make_grid_canvas(
        get_spatial_steps(input_img),
        columns=2,
        cell_width=700,
        cell_height=450,
        gap=20,
    )
    save_image(
        METHOD_DIRS["intermediate"] / f"{image_name}_spatial_intermediate.png",
        spatial_intermediate
    )

    frequency_intermediate = make_grid_canvas(
        get_frequency_steps(input_img),
        columns=2,
        cell_width=700,
        cell_height=450,
        gap=20,
    )
    save_image(
        METHOD_DIRS["intermediate"] / f"{image_name}_frequency_intermediate.png",
        frequency_intermediate
    )

    restoration_intermediate = make_grid_canvas(
        get_restoration_steps(input_img),
        columns=2,
        cell_width=700,
        cell_height=450,
        gap=20,
    )
    save_image(
        METHOD_DIRS["intermediate"] / f"{image_name}_restoration_intermediate.png",
        restoration_intermediate
    )

    metrics = {
        "Spatial": calculate_metrics(input_img, spatial_out),
        "Frequency": calculate_metrics(input_img, frequency_out),
        "Restoration": calculate_metrics(input_img, restoration_out),
    }
    save_metric_graphs(image_name, metrics, METHOD_DIRS["graphs"])
    return metrics


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    for mdir in METHOD_DIRS.values():
        ensure_dir(mdir)

    image_paths = list_images(INPUT_DIR)
    if not image_paths:
        print(f"No images found in: {INPUT_DIR}")
        return

    all_metrics = {}
    for image_path in image_paths:
        print(f"Processing: {image_path.name}")
        all_metrics[image_path.stem] = process_image(image_path)

    write_metrics_csv(all_metrics, OUTPUT_DIR / "metrics_summary.csv")
    save_summary_table(all_metrics, METHOD_DIRS["graphs"])


if __name__ == "__main__":
    main()
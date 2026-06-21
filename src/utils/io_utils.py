from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def list_images(input_dir: Path) -> List[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS]
    )

def read_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise ValueError(f"Image file does not exist: {path}")

    file_bytes = np.fromfile(str(path), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError(f"Couldn't read image: {path}")
    return image_bgr

def save_image(path: Path, image: np.ndarray) -> None:
    ensure_dir(path.parent)

    ext = path.suffix
    if ext == "":
        ext = ".png"
        path = path.with_suffix(ext)

    success, encoded = cv2.imencode(ext, image)
    if not success:
        raise ValueError(f"Couldn't encode image for saving: {path}")

    encoded.tofile(str(path))

def resize(image: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(image, (new_w, new_h), interpolation=interpolation)

def put_label(image: np.ndarray, text: str) -> np.ndarray:
    labeled = image.copy()
    h, w = labeled.shape[:2]

    overlay_h = max(42, h // 12)
    cv2.rectangle(labeled, (0, 0), (w, overlay_h), (20, 20, 20), -1)

    cv2.putText(
        labeled,
        text,
        (15, int(overlay_h * 0.7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.7, h / 900.0),
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return labeled

def place_in_cell(image: np.ndarray, cell_width: int, cell_height: int) -> np.ndarray:
    canvas = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)

    h, w = image.shape[:2]
    y = (cell_height - h) // 2
    x = (cell_width - w) // 2

    canvas[y:y + h, x:x + w] = image
    return canvas

def make_canvas(images_with_titles: List[Tuple[str, np.ndarray]], cell_width: int = 700,
                cell_height: int = 450, gap: int = 20) -> np.ndarray:

    if len(images_with_titles) != 4:
        raise ValueError("make_canvas function requires 4 images")

    prepared = []
    for title, img in images_with_titles:
        resized = resize(img, cell_width, cell_height)
        labeled = put_label(resized, title)
        cell = place_in_cell(labeled, cell_width, cell_height)
        prepared.append(cell)

    total_h = cell_height * 2 + gap
    total_w = cell_width * 2 + gap
    board = np.zeros((total_h, total_w, 3), dtype=np.uint8)

    board[0:cell_height, 0:cell_width] = prepared[0]
    board[0:cell_height, cell_width + gap:cell_width * 2 + gap] = prepared[1]
    board[cell_height + gap:cell_height * 2 + gap, 0:cell_width] = prepared[2]
    board[cell_height + gap:cell_height * 2 + gap, cell_width + gap:cell_width * 2 + gap] = prepared[3]

    return board

def to_bgr_u8(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        if image.dtype != np.uint8:
            scale = 255.0 if float(image.max()) <= 1.0 else 1.0
            image = np.clip(image * scale, 0, 255).astype(np.uint8)
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.dtype != np.uint8:
        scale = 255.0 if float(image.max()) <= 1.0 else 1.0
        image = np.clip(image * scale, 0, 255).astype(np.uint8)

    return image

def make_grid_canvas(images_with_titles: List[Tuple[str, np.ndarray]], columns: int = 4,
                     cell_width: int = 700, cell_height: int = 450, gap: int = 20) -> np.ndarray:
    if not images_with_titles:
        raise ValueError("make_grid_canvas requires at least 1 image")

    prepared = []
    for title, img in images_with_titles:
        img_bgr = to_bgr_u8(img)
        resized = resize(img_bgr, cell_width, cell_height)
        labeled = put_label(resized, title)
        cell = place_in_cell(labeled, cell_width, cell_height)
        prepared.append(cell)

    rows = (len(prepared) + columns - 1) // columns
    total_h = rows * cell_height + (rows - 1) * gap
    total_w = columns * cell_width + (columns - 1) * gap
    board = np.zeros((total_h, total_w, 3), dtype=np.uint8)

    for i, cell in enumerate(prepared):
        r = i // columns
        c = i % columns
        y = r * (cell_height + gap)
        x = c * (cell_width + gap)
        board[y:y + cell_height, x:x + cell_width] = cell

    return board
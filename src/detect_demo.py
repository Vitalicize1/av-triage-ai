"""Run YOLOv8n on one small street image and save an annotated result."""

from pathlib import Path
from urllib.request import urlopen

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "samples"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_PATH = INPUT_DIR / "street.jpg"
ANNOTATED_PATH = OUTPUT_DIR / "street_annotated.jpg"
IMAGE_URL = "https://ultralytics.com/images/bus.jpg"


def download_sample_image() -> Path:
    """Download one sample street image if it is not already present."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not IMAGE_PATH.exists():
        with urlopen(IMAGE_URL, timeout=30) as response:
            IMAGE_PATH.write_bytes(response.read())
    return IMAGE_PATH


def main() -> None:
    image_path = download_sample_image()
    model = YOLO(str(ROOT / "yolov8n.pt"))
    results = model(str(image_path), verbose=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = results[0]
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        x1, y1, x2, y2 = (round(value, 2) for value in box.xyxy[0].tolist())
        print(
            f"class={result.names[class_id]} confidence={confidence:.3f} "
            f"box=({x1}, {y1}, {x2}, {y2})"
        )

    annotated = result.plot()
    cv2.imwrite(str(ANNOTATED_PATH), annotated)
    print(f"Saved annotated image to {ANNOTATED_PATH}")


if __name__ == "__main__":
    main()


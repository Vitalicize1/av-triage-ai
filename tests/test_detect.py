from pathlib import Path

from ultralytics import YOLO

from src.detect_demo import download_sample_image


ROOT = Path(__file__).resolve().parents[1]


def test_sample_image_has_detection():
    image_path = download_sample_image()
    model = YOLO(str(ROOT / "yolov8n.pt"))
    results = model(str(image_path), verbose=False)
    assert len(results[0].boxes) > 0


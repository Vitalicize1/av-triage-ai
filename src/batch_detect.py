"""Run YOLOv8n on every image in a folder and save detections to a CSV.

Usage: python src/batch_detect.py [--images data/samples] [--out outputs]
"""

from pathlib import Path
import argparse

import cv2
import pandas as pd
from ultralytics import YOLO


COLUMNS = ["image", "class_name", "confidence", "x1", "y1", "x2", "y2", "box_area"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def detect_folder(
    images_dir: Path,
    out_dir: Path,
    model_name: str = "yolov8n.pt",
    min_conf: float = 0.1,
) -> pd.DataFrame:
    model = YOLO(model_name)
    annotated_dir = out_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    for img_path in images:
        # Low min_conf is intentional: weak guesses are failure candidates.
        result = model(str(img_path), conf=min_conf, verbose=False)[0]
        for box in result.boxes:
            x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
            rows.append(
                {
                    "image": img_path.name,
                    "class_name": result.names[int(box.cls)],
                    "confidence": round(float(box.conf), 4),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "box_area": round((x2 - x1) * (y2 - y1), 1),
                }
            )
        cv2.imwrite(str(annotated_dir / img_path.name), result.plot())
        print(f"{img_path.name}: {len(result.boxes)} detections")

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(out_dir / "detections.csv", index=False)
    print(f"Wrote {len(df)} detections from {len(images)} images to {out_dir / 'detections.csv'}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/samples")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="yolov8n.pt")
    args = ap.parse_args()
    detect_folder(Path(args.images), Path(args.out), args.model)


if __name__ == "__main__":
    main()


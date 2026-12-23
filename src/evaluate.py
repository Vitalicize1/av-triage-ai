"""Compare YOLOv8n CAM_FRONT predictions with nuScenes ground truth."""

from pathlib import Path
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATAROOT = ROOT / "data/nuscenes"
GT_CSV = ROOT / "outputs/gt_boxes.csv"
OUTPUT_DIR = ROOT / "outputs"
MATCHES_CSV = OUTPUT_DIR / "matches.csv"
FALSE_POSITIVES_CSV = OUTPUT_DIR / "false_positives.csv"
WORST_DIR = OUTPUT_DIR / "worst_misses"
CLASSES = {"car", "person", "bicycle", "motorcycle", "bus", "truck"}
GT_COLUMNS = [
    "image", "scene", "is_night", "is_rain", "gt_class", "x1", "y1", "x2", "y2",
    "box_area", "distance_m", "visibility",
]
MATCH_COLUMNS = GT_COLUMNS + ["matched", "best_iou", "pred_confidence"]
FP_COLUMNS = ["image", "pred_class", "confidence", "x1", "y1", "x2", "y2", "box_area"]


def iou(box_a, box_b) -> float:
    """Return intersection over union for two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_predictions(gt_boxes, predictions, threshold: float = 0.5):
    """Greedily match highest-confidence predictions to same-class GT boxes."""
    matches = [{"matched": False, "best_iou": 0.0, "pred_confidence": None} for _ in gt_boxes]
    used_gt = set()
    unmatched_predictions = []
    for pred_index in sorted(range(len(predictions)), key=lambda i: predictions[i]["confidence"], reverse=True):
        prediction = predictions[pred_index]
        candidates = [
            (iou(prediction["box"], gt["box"]), gt_index)
            for gt_index, gt in enumerate(gt_boxes)
            if gt_index not in used_gt and gt["class_name"] == prediction["class_name"]
        ]
        best = max(candidates, default=(0.0, None))
        if best[1] is not None:
            best_iou, gt_index = best
            matches[gt_index]["best_iou"] = best_iou
            if best_iou >= threshold:
                used_gt.add(gt_index)
                matches[gt_index].update(matched=True, pred_confidence=prediction["confidence"])
                continue
        unmatched_predictions.append(prediction)

    for gt_index, gt in enumerate(gt_boxes):
        if matches[gt_index]["matched"]:
            continue
        same_class = [
            iou(gt["box"], prediction["box"])
            for prediction in predictions
            if prediction["class_name"] == gt["class_name"]
        ]
        matches[gt_index]["best_iou"] = max(same_class, default=0.0)
    return matches, unmatched_predictions


def load_predictions(model, image_path: Path):
    result = model(str(image_path), conf=0.25, verbose=False)[0]
    predictions = []
    for box in result.boxes:
        class_name = result.names[int(box.cls[0])]
        if class_name not in CLASSES:
            continue
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        predictions.append(
            {
                "class_name": class_name,
                "confidence": float(box.conf[0]),
                "box": (x1, y1, x2, y2),
            }
        )
    return predictions


def draw_worst_misses(gt_df: pd.DataFrame, predictions_by_image: dict, image_rows: dict) -> None:
    WORST_DIR.mkdir(parents=True, exist_ok=True)
    missed = gt_df[(~gt_df["matched"]) & (gt_df["visibility"] == "v80-100")]
    missed = missed.sort_values("distance_m").head(10)
    for index, row in missed.reset_index(drop=True).iterrows():
        image = image_rows[row["image"]].copy()
        for prediction in predictions_by_image.get(row["image"], []):
            x1, y1, x2, y2 = prediction["box"]
            cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (0, 255, 0), 2)
        cv2.rectangle(
            image,
            (round(row.x1), round(row.y1)),
            (round(row.x2), round(row.y2)),
            (0, 0, 255),
            3,
        )
        output = WORST_DIR / f"{index + 1:02d}_{Path(row['image']).name}_{row['gt_class']}.jpg"
        cv2.imwrite(str(output), image)


def print_report(matches: pd.DataFrame, false_positives: pd.DataFrame) -> None:
    total_gt = len(matches)
    matched = int(matches["matched"].sum())
    total_predictions = matched + len(false_positives)
    print(f"Overall recall: {matched / total_gt:.3f} ({matched}/{total_gt})")
    print(f"Overall precision: {matched / total_predictions:.3f} ({matched}/{total_predictions})")

    def report_recall(grouped, label):
        print(f"\nRecall by {label}:")
        for key, group in grouped:
            print(f"  {key}: {group['matched'].mean():.3f} ({int(group['matched'].sum())}/{len(group)})")

    report_recall(matches.groupby("gt_class"), "class")
    report_recall(matches.groupby("distance_bucket", observed=True), "distance bucket")
    report_recall(matches.groupby(matches["is_night"].map({True: "night", False: "day"})), "night/day")
    report_recall(matches.groupby(matches["is_rain"].map({True: "rain", False: "dry"})), "rain/dry")
    report_recall(matches.groupby("visibility"), "visibility")


def save_charts(matches: pd.DataFrame) -> None:
    recall_class = matches.groupby("gt_class")["matched"].mean().sort_values()
    recall_class.plot.barh(title="Recall by class", xlim=(0, 1), color="#3b6ea5")
    plt.xlabel("Recall")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "recall_by_class.png", dpi=150)
    plt.close()

    recall_distance = matches.groupby("distance_bucket", observed=True)["matched"].mean()
    recall_distance.plot.bar(title="Recall by distance", ylim=(0, 1), color="#3b6ea5")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "recall_by_distance.png", dpi=150)
    plt.close()


def evaluate(model_path: Path = ROOT / "yolov8n.pt") -> None:
    # Keep the long mini-split evaluation stable on laptops with limited thread slots.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    gt_df = pd.read_csv(GT_CSV)
    model = YOLO(str(model_path))
    all_match_rows, false_positive_rows = [], []
    predictions_by_image, image_rows = {}, {}

    for image_name, image_gt in gt_df.groupby("image", sort=True):
        image_path = DATAROOT / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(image_path)
        image_rows[image_name] = image
        gt_boxes = [
            {"class_name": row.gt_class, "box": (row.x1, row.y1, row.x2, row.y2)}
            for row in image_gt.itertuples()
        ]
        predictions = load_predictions(model, image_path)
        predictions_by_image[image_name] = predictions
        match_rows, unmatched = match_predictions(gt_boxes, predictions)
        for row, match in zip(image_gt.to_dict("records"), match_rows):
            row.update(match)
            all_match_rows.append(row)
        for prediction in unmatched:
            x1, y1, x2, y2 = prediction["box"]
            false_positive_rows.append(
                {
                    "image": image_name,
                    "pred_class": prediction["class_name"],
                    "confidence": prediction["confidence"],
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "box_area": (x2 - x1) * (y2 - y1),
                }
            )

    matches = pd.DataFrame(all_match_rows, columns=MATCH_COLUMNS)
    matches["distance_bucket"] = pd.cut(
        matches["distance_m"], bins=[0, 20, 40, np.inf], labels=["0-20m", "20-40m", "40m+"], right=False
    )
    false_positives = pd.DataFrame(false_positive_rows, columns=FP_COLUMNS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matches[MATCH_COLUMNS].to_csv(MATCHES_CSV, index=False)
    false_positives.to_csv(FALSE_POSITIVES_CSV, index=False)
    print_report(matches, false_positives)
    save_charts(matches)
    draw_worst_misses(matches, predictions_by_image, image_rows)
    print(f"Wrote {len(matches)} GT rows to {MATCHES_CSV}")
    print(f"Wrote {len(false_positives)} unmatched predictions to {FALSE_POSITIVES_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "yolov8n.pt")
    evaluate(parser.parse_args().model)


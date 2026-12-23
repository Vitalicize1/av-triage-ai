"""Compare YOLOv8n CAM_FRONT predictions with nuScenes ground truth."""

from pathlib import Path
import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[1]
DATAROOT = ROOT / "data/nuscenes"
GT_CSV = ROOT / "outputs/gt_boxes.csv"
GT_STATS = ROOT / "outputs/gt_stats.json"
OUTPUT_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"
RESULTS_JSON = DOCS_DIR / "results.json"
TRIAGE_CASES_JSON = DOCS_DIR / "triage_cases.json"
MATCHES_CSV = OUTPUT_DIR / "matches.csv"
FALSE_POSITIVES_CSV = OUTPUT_DIR / "false_positives.csv"
WORST_DIR = OUTPUT_DIR / "worst_misses"
CLASSES = {"car", "person", "bicycle", "motorcycle", "bus", "truck"}
VEHICLE_CLASSES = {"car", "truck", "bus"}
GT_COLUMNS = [
    "image", "scene", "is_night", "is_rain", "gt_class", "x1", "y1", "x2", "y2",
    "box_area", "in_frame_ratio", "distance_m", "visibility",
]
MATCH_COLUMNS = GT_COLUMNS + ["matched", "best_iou", "pred_confidence"]
FP_COLUMNS = ["image", "pred_class", "confidence", "x1", "y1", "x2", "y2", "box_area"]
PREVIOUS_GREEDY_RECALL = 0.3260495948931991
TICKET001_SOURCE_IMAGE = "samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800989912460.jpg"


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


def optimal_iou_pairs(iou_matrix: np.ndarray, threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Maximize valid-pair count first, then total IoU among valid pairs."""
    if iou_matrix.size == 0:
        return []
    cost = np.where(iou_matrix >= threshold, 1.0 - iou_matrix, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(row), int(col), float(iou_matrix[row, col]))
        for row, col in zip(rows, cols)
        if iou_matrix[row, col] >= threshold
    ]


def match_predictions(gt_boxes, predictions, threshold: float = 0.5):
    """Optimally match same-class predictions to GT boxes by maximum total IoU."""
    matches = [{"matched": False, "best_iou": 0.0, "pred_confidence": None} for _ in gt_boxes]
    unmatched_predictions = []
    accepted_predictions = set()
    for class_name in sorted({gt["class_name"] for gt in gt_boxes} | {p["class_name"] for p in predictions}):
        gt_indices = [i for i, gt in enumerate(gt_boxes) if gt["class_name"] == class_name]
        pred_indices = [i for i, pred in enumerate(predictions) if pred["class_name"] == class_name]
        if not gt_indices or not pred_indices:
            continue
        matrix = np.array(
            [[iou(predictions[p]["box"], gt_boxes[g]["box"]) for g in gt_indices] for p in pred_indices]
        )
        for pred_position, gt_position, score in optimal_iou_pairs(matrix, threshold):
            pred_index = pred_indices[pred_position]
            gt_index = gt_indices[gt_position]
            matches[gt_index]["best_iou"] = score
            matches[gt_index].update(
                matched=True,
                pred_confidence=predictions[pred_index]["confidence"],
            )
            accepted_predictions.add(pred_index)

    for gt_index, gt in enumerate(gt_boxes):
        if matches[gt_index]["matched"]:
            continue
        same_class = [
            iou(gt["box"], prediction["box"])
            for prediction in predictions
            if prediction["class_name"] == gt["class_name"]
        ]
        matches[gt_index]["best_iou"] = max(same_class, default=0.0)
    unmatched_predictions.extend(
        prediction for index, prediction in enumerate(predictions) if index not in accepted_predictions
    )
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


def class_agnostic_stats(matches: pd.DataFrame, predictions_by_image: dict) -> tuple[int, int, int, int]:
    vehicle_gt = matches[matches["gt_class"].isin(VEHICLE_CLASSES)]
    agnostic_matched = 0
    wrong_label = 0
    for row in matches.itertuples():
        predictions = predictions_by_image.get(row.image, [])
        same_class = any(
            prediction["class_name"] == row.gt_class
            and iou((row.x1, row.y1, row.x2, row.y2), prediction["box"]) >= 0.5
            for prediction in predictions
        )
        different_class = any(
            prediction["class_name"] != row.gt_class
            and iou((row.x1, row.y1, row.x2, row.y2), prediction["box"]) >= 0.5
            for prediction in predictions
        )
        if row.gt_class in VEHICLE_CLASSES and any(
            prediction["class_name"] in VEHICLE_CLASSES
            and iou((row.x1, row.y1, row.x2, row.y2), prediction["box"]) >= 0.5
            for prediction in predictions
        ):
            agnostic_matched += 1
        if not same_class and different_class:
            wrong_label += 1
    return len(vehicle_gt), agnostic_matched, int(vehicle_gt["matched"].sum()), wrong_label


def select_worst_misses(gt_df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Choose diverse close misses: one per scene, with night and class coverage."""
    candidates = gt_df[
        (~gt_df["matched"])
        & (gt_df["visibility"] == "v80-100")
        & (gt_df["in_frame_ratio"] >= 0.7)
    ].sort_values("distance_m")
    selected = []
    used_scenes = set()

    def add_first(frame: pd.DataFrame) -> None:
        if len(selected) >= limit:
            return
        for _, row in frame.iterrows():
            if row["scene"] not in used_scenes:
                selected.append(row)
                used_scenes.add(row["scene"])
                return

    add_first(candidates[candidates["image"] == TICKET001_SOURCE_IMAGE])
    add_first(candidates[candidates["is_night"]])
    for class_name in candidates["gt_class"].drop_duplicates():
        add_first(candidates[candidates["gt_class"] == class_name])
    for _, row in candidates.iterrows():
        if len(selected) >= limit:
            break
        if row["scene"] not in used_scenes:
            selected.append(row)
            used_scenes.add(row["scene"])
    return pd.DataFrame(selected).reset_index(drop=True)


def draw_worst_misses(gt_df: pd.DataFrame, predictions_by_image: dict, limit: int = 10) -> pd.DataFrame:
    """Reload only the selected miss images and draw GT red / predictions green."""
    WORST_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    selected = select_worst_misses(gt_df, limit)
    for index, row in selected.iterrows():
        image = cv2.imread(str(DATAROOT / row["image"]))
        if image is None:
            raise FileNotFoundError(DATAROOT / row["image"])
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
        output_name = f"worst_miss_{index + 1:02d}.jpg"
        cv2.imwrite(str(WORST_DIR / output_name), image)
        if index < 5:
            cv2.imwrite(str(DOCS_DIR / output_name), image)
    return selected


def recall_lines(grouped, label: str) -> list[str]:
    lines = [f"Recall by {label}:"]
    for key, group in grouped:
        lines.append(f"  {key}: {group['matched'].mean():.3f} ({int(group['matched'].sum())}/{len(group)})")
    return lines


def build_report(
    matches: pd.DataFrame,
    false_positives: pd.DataFrame,
    vehicle_stats: tuple[int, int, int, int],
    gt_stats: dict,
) -> str:
    total_gt = len(matches)
    matched = int(matches["matched"].sum())
    total_predictions = matched + len(false_positives)
    vehicle_total, vehicle_agnostic, vehicle_labeled, wrong_label = vehicle_stats
    lines = [
        f"Overall recall: {matched / total_gt:.3f} ({matched}/{total_gt})",
        f"Overall precision: {matched / total_predictions:.3f} ({matched}/{total_predictions})",
        "",
        *recall_lines(matches.groupby("gt_class"), "class"),
        "",
        *recall_lines(matches.groupby("distance_bucket", observed=True), "distance bucket"),
        "",
        *recall_lines(matches.groupby(matches["is_night"].map({True: "night", False: "day"})), "night/day"),
        "",
        *recall_lines(matches.groupby(matches["is_rain"].map({True: "rain", False: "dry"})), "rain/dry"),
        "",
        *recall_lines(matches.groupby("visibility"), "visibility"),
        "",
        *recall_lines(
            matches.groupby(matches["in_frame_ratio"].ge(0.5).map({True: ">=0.5", False: "<0.5"})),
            "in-frame ratio",
        ),
        "",
        f"Vehicle recall (class-labeled, car/truck/bus): {vehicle_labeled / vehicle_total:.3f} ({vehicle_labeled}/{vehicle_total})",
        f"Vehicle recall (class-agnostic): {vehicle_agnostic / vehicle_total:.3f} ({vehicle_agnostic}/{vehicle_total})",
        f"GT boxes seen with a wrong class at IoU >= 0.5: {wrong_label}",
        f"GT boxes dropped by depth check: {gt_stats.get('depth_skipped', 0)}",
        f"GT boxes with any corner behind z <= 0.1 before depth check: {gt_stats.get('behind_corner_count', 0)}",
        f"GT boxes dropped by min_box_area: {gt_stats.get('area_filtered', 0)}",
    ]
    return "\n".join(lines)


def save_charts(matches: pd.DataFrame) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    recall_class = matches.groupby("gt_class")["matched"].mean().sort_values()
    recall_class.plot.barh(title="Recall by class", xlim=(0, 1), color="#3b6ea5")
    plt.xlabel("Recall")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "recall_by_class.png", dpi=150)
    plt.savefig(DOCS_DIR / "recall_by_class.png", dpi=150)
    plt.close()

    recall_distance = matches.groupby("distance_bucket", observed=True)["matched"].mean()
    recall_distance.plot.bar(title="Recall by distance", ylim=(0, 1), color="#3b6ea5")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "recall_by_distance.png", dpi=150)
    plt.savefig(DOCS_DIR / "recall_by_distance.png", dpi=150)
    plt.close()


def write_results_doc(report: str, worst_rows: pd.DataFrame, current_recall: float) -> None:
    delta = current_recall - PREVIOUS_GREEDY_RECALL
    lines = [
        "# Evaluation results", "", "```text", report, "```", "",
        "## Matching change", "",
        f"Optimal per-class IoU matching changed overall recall from {PREVIOUS_GREEDY_RECALL:.3f} "
        f"under the previous greedy matcher to {current_recall:.3f} ({delta:+.3f}).",
        "",
        "## Five closest fully visible, in-frame misses", "",
    ]
    for index, row in worst_rows.head(5).iterrows():
        lines.append(
            f"- `worst_miss_{index + 1:02d}.jpg`: image `{row['image']}`, scene `{row['scene']}`, "
            f"class `{row['gt_class']}`, distance `{row['distance_m']:.3f} m`, "
            f"visibility `{row['visibility']}`, best IoU `{row['best_iou']:.3f}`."
        )
    DOCS_DIR.joinpath("RESULTS.md").write_text("\n".join(lines) + "\n")


def metric(group: pd.DataFrame) -> dict:
    matched = int(group["matched"].sum())
    total = len(group)
    return {"recall": matched / total if total else 0.0, "matched": matched, "total": total}


def write_results_json(matches: pd.DataFrame, precision: float) -> None:
    results = {
        "overall": {**metric(matches), "precision": precision},
        "fully_visible": metric(matches[(matches["visibility"] == "v80-100") & (matches["in_frame_ratio"] >= 0.7)]),
        "night": metric(matches[matches["is_night"]]),
        "cyclist": metric(matches[matches["gt_class"] == "bicycle"]),
        "charts": {
            "class": "recall_by_class.png",
            "distance": "recall_by_distance.png",
        },
    }
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2) + "\n")


def write_triage_cases(worst_rows: pd.DataFrame) -> None:
    cases = []
    for index, row in worst_rows.head(5).iterrows():
        cases.append(
            {
                "id": f"{index + 1:03d}",
                "image": f"worst_miss_{index + 1:02d}.jpg",
                "source_image": row["image"],
                "scene": row["scene"],
                "gt_class": row["gt_class"],
                "distance_m": float(row["distance_m"]),
                "visibility": row["visibility"],
                "best_iou": float(row["best_iou"]),
                "in_frame_ratio": float(row["in_frame_ratio"]),
                "is_night": bool(row["is_night"]),
                "is_rain": bool(row["is_rain"]),
            }
        )
    TRIAGE_CASES_JSON.write_text(json.dumps(cases, indent=2) + "\n")


def evaluate(model_path: Path = ROOT / "yolov8n.pt") -> None:
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    gt_df = pd.read_csv(GT_CSV)
    model = YOLO(str(model_path))
    all_match_rows, false_positive_rows = [], []
    predictions_by_image = {}

    for image_name, image_gt in gt_df.groupby("image", sort=True):
        image_path = DATAROOT / image_name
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
    vehicle_stats = class_agnostic_stats(matches, predictions_by_image)
    gt_stats = json.loads(GT_STATS.read_text()) if GT_STATS.exists() else {}
    report = build_report(matches, false_positives, vehicle_stats, gt_stats)
    print(report)
    save_charts(matches)
    worst_rows = draw_worst_misses(matches, predictions_by_image)
    matched = int(matches["matched"].sum())
    total_predictions = matched + len(false_positives)
    write_results_doc(report, worst_rows, matched / len(matches) if len(matches) else 0.0)
    write_results_json(matches, matched / total_predictions if total_predictions else 0.0)
    write_triage_cases(worst_rows)
    print(f"\nWrote {len(matches)} GT rows to {MATCHES_CSV}")
    print(f"Wrote {len(false_positives)} unmatched predictions to {FALSE_POSITIVES_CSV}")
    print(f"Wrote results and charts to {DOCS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "yolov8n.pt")
    evaluate(parser.parse_args().model)

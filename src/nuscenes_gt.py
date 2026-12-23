"""Project nuScenes CAM_FRONT 3D ground-truth boxes into 2D image boxes."""

from pathlib import Path
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points


VERSION = "v1.0-mini"
DATAROOT = Path("data/nuscenes")
OUTPUT_CSV = Path("outputs/gt_boxes.csv")
GT_STATS = Path("outputs/gt_stats.json")
PREVIEW_DIR = Path("outputs/gt_preview")
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900

# nuScenes categories not represented by YOLO's COCO classes are deliberately skipped.
CATEGORY_MAP = {
    "vehicle.car": "car",
    "human.pedestrian.*": "person",
    "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bus.*": "bus",
    "vehicle.truck": "truck",
}
CSV_COLUMNS = [
    "image",
    "scene",
    "is_night",
    "is_rain",
    "gt_class",
    "x1",
    "y1",
    "x2",
    "y2",
    "box_area",
    "distance_m",
    "visibility",
]


def scene_flags(description: str) -> tuple[bool, bool]:
    text = description.lower()
    is_night = any(word in text for word in ("night", "nighttime", "evening"))
    is_rain = any(word in text for word in ("rain", "rainy", "wet"))
    return is_night, is_rain


def map_category(category: str) -> str | None:
    if category in CATEGORY_MAP:
        return CATEGORY_MAP[category]
    for pattern, mapped in CATEGORY_MAP.items():
        if pattern.endswith(".*") and category.startswith(pattern[:-1]):
            return mapped
    return None


def project_box(box, intrinsic: np.ndarray, width: int, height: int):
    corners = box.corners()
    if not np.all(corners[2, :] > 0.1):
        return None
    projected = view_points(corners, intrinsic, normalize=True)[:2, :].T
    x1, y1 = projected.min(axis=0)
    x2, y2 = projected.max(axis=0)
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def main(min_box_area: float = 0.0) -> None:
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    preview_candidates = []
    depth_skipped = 0
    area_filtered = 0

    for sample in nusc.sample:
        cam_token = sample["data"]["CAM_FRONT"]
        sample_data = nusc.get("sample_data", cam_token)
        scene = nusc.get("scene", sample["scene_token"])
        is_night, is_rain = scene_flags(scene["description"])
        _, boxes, intrinsic = nusc.get_sample_data(
            cam_token, box_vis_level=BoxVisibility.ANY
        )
        image_path = DATAROOT / sample_data["filename"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read {image_path}")
        height, width = image.shape[:2]

        drawn = image.copy()
        projected_count = 0
        for box in boxes:
            gt_class = map_category(box.name)
            if gt_class is None:
                continue
            coords = project_box(box, intrinsic, width, height)
            if coords is None:
                depth_skipped += 1
                continue
            x1, y1, x2, y2 = coords
            box_area = (x2 - x1) * (y2 - y1)
            if box_area < min_box_area:
                area_filtered += 1
                continue
            distance_m = float(np.linalg.norm(box.center))
            if distance_m <= 0:
                continue
            annotation = nusc.get("sample_annotation", box.token)
            visibility = nusc.get("visibility", annotation["visibility_token"])["level"]
            rows.append(
                {
                    "image": sample_data["filename"],
                    "scene": scene["name"],
                    "is_night": is_night,
                    "is_rain": is_rain,
                    "gt_class": gt_class,
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "box_area": round(box_area, 2),
                    "distance_m": round(distance_m, 3),
                    "visibility": visibility,
                }
            )
            cv2.rectangle(drawn, (round(x1), round(y1)), (round(x2), round(y2)), (0, 255, 0), 2)
            cv2.putText(
                drawn,
                gt_class,
                (round(x1), max(18, round(y1) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
            projected_count += 1

        if projected_count:
            preview_candidates.append((is_night, sample_data["filename"], drawn))

    selected = preview_candidates[:5]
    if not any(item[0] for item in selected):
        night_candidate = next((item for item in preview_candidates if item[0]), None)
        if night_candidate:
            selected = selected[:4] + [night_candidate]
    for index, (_, filename, image) in enumerate(selected, start=1):
        output_path = PREVIEW_DIR / f"{index:02d}_{Path(filename).name}"
        cv2.imwrite(str(output_path), image)

    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(OUTPUT_CSV, index=False)
    GT_STATS.write_text(json.dumps({
        "rows": len(rows),
        "depth_skipped": depth_skipped,
        "area_filtered": area_filtered,
        "min_box_area": min_box_area,
    }, indent=2) + "\n")
    print(f"Wrote {len(rows)} ground-truth boxes to {OUTPUT_CSV}")
    print(f"Skipped {depth_skipped} boxes with a corner at or behind camera depth z <= 0.1")
    print(f"Dropped {area_filtered} rows below min_box_area={min_box_area}")
    print(f"Saved {len(selected)} previews to {PREVIEW_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--min-box-area",
        type=float,
        default=0.0,
        help="Drop projected boxes smaller than this many pixels (default: 0)",
    )
    main(parser.parse_args().min_box_area)


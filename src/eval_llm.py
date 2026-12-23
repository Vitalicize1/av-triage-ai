"""Prepare and score Ollama-generated bug tickets against review labels."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

try:
    from src.evaluate import iou
    from src.llm import draft_ticket
except ModuleNotFoundError:  # direct execution: `python src/eval_llm.py`
    from evaluate import iou
    from llm import draft_ticket


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"
CASES_PATH = DOCS / "llm_cases.json"
LABELS_PATH = DOCS / "llm_labels.json"
TICKETS_PATH = DOCS / "llm_tickets.json"
MATCHES = OUTPUTS / "matches.csv"
FALSE_POSITIVES = OUTPUTS / "false_positives.csv"


def _prediction_context(matches: pd.DataFrame, false_positives: pd.DataFrame) -> dict:
    by_image = {}
    for row in false_positives.itertuples():
        by_image.setdefault(row.image, []).append(row)
    return by_image


def build_cases(limit: int = 20) -> tuple[list[dict], dict]:
    matches = pd.read_csv(MATCHES)
    false_positives = pd.read_csv(FALSE_POSITIVES)
    predictions = _prediction_context(matches, false_positives)
    candidates = []
    for index, row in matches[~matches["matched"]].iterrows():
        same, different = [], []
        gt_box = (row.x1, row.y1, row.x2, row.y2)
        for pred in predictions.get(row.image, []):
            score = iou(gt_box, (pred.x1, pred.y1, pred.x2, pred.y2))
            (same if pred.pred_class == row.gt_class else different).append((score, pred))
        nearest = max(same, key=lambda item: item[0], default=(0.0, None))
        wrong_label = max(different, key=lambda item: item[0], default=(0.0, None))
        categories = []
        if row.is_night:
            categories.append("night")
        if row.distance_m >= 40:
            categories.append("far")
        if row.visibility in {"v0-40", "v40-60"}:
            categories.append("occluded")
        if row.in_frame_ratio < 0.7:
            categories.append("truncated")
        if wrong_label[0] >= 0.5:
            categories.append("wrong-label")
        if row.is_rain:
            categories.append("rain")
        candidates.append({"index": index, "row": row, "nearest": nearest, "wrong": wrong_label, "categories": categories})

    selected = []
    scene_counts = {}

    def add_first(predicate):
        for candidate in candidates:
            if len(selected) >= limit:
                return
            scene = candidate["row"].scene
            if predicate(candidate) and candidate not in selected and scene_counts.get(scene, 0) < 3:
                selected.append(candidate)
                scene_counts[scene] = scene_counts.get(scene, 0) + 1
                return

    for category in ("night", "wrong-label", "far", "occluded", "truncated", "rain"):
        for _ in range(3):
            add_first(lambda item, category=category: category in item["categories"])
    for class_name in ("car", "person", "bicycle", "motorcycle", "bus", "truck"):
        add_first(lambda item, class_name=class_name: item["row"].gt_class == class_name)
    for candidate in candidates:
        add_first(lambda item, index=candidate["index"]: item["index"] == index)
        if len(selected) >= limit:
            break

    cases = []
    labels = {}
    for number, item in enumerate(selected, 1):
        row = item["row"]
        nearest_confidence = None if item["nearest"][1] is None else float(item["nearest"][1].confidence)
        wrong_class = None if item["wrong"][1] is None else item["wrong"][1].pred_class
        case = {
            "id": f"{number:03d}",
            "source_image": row.image,
            "scene": row.scene,
            "gt_class": row.gt_class,
            "distance_m": round(float(row.distance_m), 3),
            "visibility": row.visibility,
            "in_frame_ratio": round(float(row.in_frame_ratio), 3),
            "best_iou": round(float(row.best_iou), 6),
            "nearest_pred_confidence": None if nearest_confidence is None else round(nearest_confidence, 6),
            "wrong_label_class": wrong_class,
            "is_night": bool(row.is_night),
            "is_rain": bool(row.is_rain),
            "image_width": 1600,
            "image_height": 900,
        }
        cases.append(case)
        if wrong_class and item["wrong"][0] >= 0.5:
            cause = "class_confusion"
        elif row.in_frame_ratio < 0.7:
            cause = "truncation"
        elif row.is_night:
            cause = "low_light"
        elif row.distance_m >= 40:
            cause = "distance_small_object"
        elif row.visibility in {"v0-40", "v40-60"}:
            cause = "occlusion"
        else:
            cause = "other"
        labels[case["id"]] = {
            "verdict": "Eval artifact" if cause == "truncation" else "Real failure",
            "suspected_cause": cause,
        }
    return cases, labels


def score_tickets(cases: list[dict], labels: dict, tickets: dict, elapsed: list[float]) -> dict:
    valid = [ticket for ticket in tickets.values() if ticket.get("status") != "failed"]
    verdict_hits = sum(ticket.get("verdict") == labels[case_id]["verdict"] for case_id, ticket in tickets.items() if ticket.get("status") != "failed")
    cause_hits = sum(ticket.get("suspected_cause") == labels[case_id]["suspected_cause"] for case_id, ticket in tickets.items() if ticket.get("status") != "failed")
    total = len(cases)
    return {
        "verdict_accuracy": verdict_hits / total if total else 0.0,
        "cause_accuracy": cause_hits / total if total else 0.0,
        "invalid_json_rate": (total - len(valid)) / total if total else 0.0,
        "average_seconds": sum(elapsed) / len(elapsed) if elapsed else 0.0,
        "verdict_correct": verdict_hits,
        "cause_correct": cause_hits,
        "valid": len(valid),
        "total": total,
    }


def run_version(cases: list[dict], labels: dict, version: str) -> tuple[dict, dict, list[float]]:
    tickets, elapsed = {}, []
    for case in cases:
        started = time.perf_counter()
        tickets[case["id"]] = draft_ticket(case, version=version)
        elapsed.append(time.perf_counter() - started)
    return tickets, score_tickets(cases, labels, tickets, elapsed), elapsed


def write_report(cases, labels, v1, s1, v2, s2):
    lines = ["# LLM ticket evaluation", "", "The labels are hand-review seeds generated by simple rules; edit `docs/llm_labels.json` and rerun this script after review.", "", "## v1 vs v2", "", "| Metric | v1 | v2 |", "|---|---:|---:|"]
    for label, key in (("Verdict accuracy", "verdict_accuracy"), ("Suspected-cause accuracy", "cause_accuracy"), ("Invalid-JSON rate", "invalid_json_rate"), ("Average seconds/case", "average_seconds")):
        lines.append(f"| {label} | {s1[key]:.3f} | {s2[key]:.3f} |")
    lines += ["", "v2 adds short definitions for each suspected cause, so the model has clearer boundaries between low light, small distant objects, occlusion, truncation, class confusion, and evaluation issues.", "", "## Case-by-case results", "", "| ID | Class | My verdict | v1 verdict | v1 cause | v2 verdict | v2 cause |", "|---|---|---|---|---|---|---|"]
    for case in cases:
        cid = case["id"]
        a, b = v1.get(cid, {}), v2.get(cid, {})
        lines.append(f"| {cid} | {case['gt_class']} | {labels[cid]['verdict']} / {labels[cid]['suspected_cause']} | {a.get('verdict', 'failed')} | {a.get('suspected_cause', 'failed')} | {b.get('verdict', 'failed')} | {b.get('suspected_cause', 'failed')} |")
    (DOCS / "llm_eval.md").write_text("\n".join(lines) + "\n")


def main():
    DOCS.mkdir(exist_ok=True)
    cases, labels = build_cases()
    CASES_PATH.write_text(json.dumps(cases, indent=2) + "\n")
    LABELS_PATH.write_text(json.dumps(labels, indent=2) + "\n")
    v1, s1, _ = run_version(cases, labels, "v1")
    v2, s2, _ = run_version(cases, labels, "v2")
    TICKETS_PATH.write_text(json.dumps(v2, indent=2) + "\n")
    write_report(cases, labels, v1, s1, v2, s2)
    print(json.dumps({"v1": s1, "v2": s2}, indent=2))


if __name__ == "__main__":
    main()

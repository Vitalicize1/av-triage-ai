"""Small Flask UI and JSON API for the av-triage-ai detector."""

from pathlib import Path
import json
import os
from uuid import uuid4

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename


ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
STATIC_DIR = ROOT / "static"
EXAMPLES_DIR = STATIC_DIR / "examples"
UPLOAD_DIR = STATIC_DIR / "uploads"
GENERATED_DIR = STATIC_DIR / "generated"
MODEL_PATH = ROOT / "yolov8n.pt"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
THRESHOLDS = (0.1, 0.25, 0.4, 0.6)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from ultralytics import YOLO  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
MODEL = YOLO(str(MODEL_PATH))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def threshold_value(value: str | None) -> float:
    try:
        threshold = float(value or 0.25)
    except ValueError:
        return 0.25
    return threshold if threshold in THRESHOLDS else 0.25


def example_paths() -> list[dict]:
    return [
        {"name": filename.replace("_", " ").replace(".jpg", "").title(), "filename": filename}
        for filename in ("london_bus.jpg", "city_bus.jpg", "cyclist.jpg")
        if (EXAMPLES_DIR / filename).exists()
    ]


def resolve_example(filename: str | None) -> Path | None:
    if not filename or Path(filename).name != filename:
        return None
    path = EXAMPLES_DIR / filename
    return path if path.exists() else None


def run_detection(image_path: Path, confidence: float) -> tuple[list[dict], str]:
    result = MODEL(str(image_path), conf=confidence, verbose=False)[0]
    detections = []
    for box in result.boxes:
        class_name = result.names[int(box.cls[0])]
        score = float(box.conf[0])
        x1, y1, x2, y2 = (round(float(value), 2) for value in box.xyxy[0].tolist())
        detections.append(
            {
                "class": class_name,
                "confidence": round(score, 3),
                "box": [x1, y1, x2, y2],
                "needs_review": score < 0.4,
            }
        )
    annotated = result.plot()
    output_name = f"{uuid4().hex}.jpg"
    cv2.imwrite(str(GENERATED_DIR / output_name), annotated)
    return detections, output_name


def input_image() -> tuple[Path | None, str | None]:
    example = resolve_example(request.form.get("example"))
    if example:
        return example, None
    upload = request.files.get("image")
    if not upload or not upload.filename:
        return None, "Choose a JPG/PNG street photo or one of the examples."
    if not allowed_file(upload.filename):
        return None, "That file type is not supported. Please use JPG or PNG."
    safe_name = secure_filename(upload.filename)
    destination = UPLOAD_DIR / f"{uuid4().hex}_{safe_name}"
    upload.save(destination)
    if destination.stat().st_size > app.config["MAX_CONTENT_LENGTH"]:
        destination.unlink(missing_ok=True)
        return None, "That image is larger than the 10 MB limit."
    return destination, None


def load_results() -> dict:
    path = DOCS_DIR / "results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_cases() -> list[dict]:
    path = DOCS_DIR / "triage_cases.json"
    return json.loads(path.read_text()) if path.exists() else []


def load_labels() -> dict:
    path = DOCS_DIR / "triage_labels.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_llm_tickets() -> dict:
    path = DOCS_DIR / "llm_tickets.json"
    return json.loads(path.read_text()) if path.exists() else {}


def ticket_draft(case: dict, verdict: str) -> dict:
    return {
        "title": f"YOLOv8n miss: {case['gt_class']} in {case['scene']}",
        "severity": "S3" if verdict == "Eval artifact" else "S2",
        "expected": f"Detect the {case['gt_class']} with a 2D box at IoU >= 0.5.",
        "actual": f"Best IoU was {case['best_iou']:.3f} at {case['distance_m']:.3f} m.",
        "conditions": (
            f"{'night' if case['is_night'] else 'day'}, "
            f"{'rain' if case['is_rain'] else 'dry'}, "
            f"{case['distance_m']:.3f} m, visibility {case['visibility']}"
        ),
        "cause": "No cached LLM draft is available yet.",
    }


@app.errorhandler(RequestEntityTooLarge)
def too_large(_error):
    return render_template("index.html", error="That image is larger than the 10 MB limit.", examples=example_paths()), 413


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", examples=example_paths())


@app.route("/detect", methods=["GET", "POST"])
def detect():
    if request.method == "GET":
        return render_template("index.html", examples=example_paths())
    confidence = threshold_value(request.form.get("threshold"))
    image_path, error = input_image()
    if error:
        return render_template("index.html", error=error, examples=example_paths()), 400
    detections, output_name = run_detection(image_path, confidence)
    return render_template(
        "detect_result.html",
        detections=detections,
        threshold=confidence,
        image_url=url_for("static", filename=f"generated/{output_name}"),
    )


@app.route("/api/detect", methods=["GET"])
def api_detect():
    confidence = threshold_value(request.args.get("threshold"))
    image_path = resolve_example(request.args.get("example"))
    if image_path is None:
        return jsonify({"error": "Use ?example=worst_miss_01.jpg with this GET endpoint."}), 400
    detections, _ = run_detection(image_path, confidence)
    return jsonify({"threshold": confidence, "detections": detections})


@app.route("/results", methods=["GET"])
def results():
    return render_template("results.html", results=load_results())


@app.route("/triage", methods=["GET"])
def triage():
    labels = load_labels()
    cases = [{**case, "verdict": labels.get(case["id"], {}).get("verdict", "Eval artifact")} for case in load_cases()]
    return render_template("triage.html", cases=cases)


@app.route("/triage/<case_id>", methods=["GET"])
def triage_detail(case_id):
    case = next((item for item in load_cases() if item["id"] == case_id), None)
    if case is None:
        return "Triage case not found", 404
    label = load_labels().get(case_id, {})
    verdict = label.get("verdict", "Eval artifact")
    ticket = ticket_draft(case, verdict)
    llm_ticket = load_llm_tickets().get(case_id, {})
    if llm_ticket and llm_ticket.get("status") != "failed":
        ticket = {
            "title": llm_ticket.get("title", ticket["title"]),
            "severity": llm_ticket.get("severity", ticket["severity"]),
            "expected": f"Detect the {case['gt_class']} with a 2D box at IoU >= 0.5.",
            "actual": f"Best IoU was {case['best_iou']:.3f} at {case['distance_m']:.3f} m.",
            "conditions": f"{'night' if case['is_night'] else 'day'}, {'rain' if case['is_rain'] else 'dry'}, {case['distance_m']:.3f} m, visibility {case['visibility']}",
            "cause": f"{llm_ticket.get('suspected_cause', 'other')}: {llm_ticket.get('explanation', '')}",
        }
    return render_template(
        "triage_detail.html",
        case=case,
        verdict=verdict,
        ticket=ticket,
        label_note=label.get("note", ""),
    )


@app.route("/docs/<path:filename>")
def docs_asset(filename):
    return send_from_directory(DOCS_DIR, filename)


if __name__ == "__main__":
    app.run(host=os.environ.get("FLASK_HOST", "127.0.0.1"), port=5000, debug=False)


"""Provider-neutral Ollama ticket drafting and strict JSON validation."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")
CAUSES = {
    "low_light", "distance_small_object", "occlusion", "truncation",
    "class_confusion", "matcher_or_label_issue", "other",
}
VERDICTS = {"Real failure", "Eval artifact"}
SEVERITIES = {"S1", "S2", "S3", "S4"}


def validate_ticket(value: object) -> dict:
    """Validate and normalize a model response, raising ValueError if invalid."""
    if not isinstance(value, dict):
        raise ValueError("response must be a JSON object")
    required = {"title", "severity", "verdict", "suspected_cause", "explanation"}
    if set(value) != required:
        raise ValueError("response must contain exactly the requested fields")
    if not isinstance(value["title"], str) or not value["title"].strip():
        raise ValueError("title must be non-empty text")
    if value["severity"] not in SEVERITIES:
        raise ValueError("severity must be S1-S4")
    if value["verdict"] not in VERDICTS:
        raise ValueError("invalid verdict")
    if value["suspected_cause"] not in CAUSES:
        raise ValueError("invalid suspected cause")
    if not isinstance(value["explanation"], str) or not value["explanation"].strip():
        raise ValueError("explanation must be non-empty text")
    return {key: value[key] for key in required}


def _prompt(case: dict, version: str) -> str:
    template = (PROMPT_DIR / f"ticket_{version}.txt").read_text()
    facts = {
        key: case.get(key)
        for key in (
            "gt_class", "distance_m", "visibility", "in_frame_ratio", "best_iou",
            "nearest_pred_confidence", "is_night", "is_rain", "image_width", "image_height",
        )
    }
    return template.replace("{{CASE_FACTS}}", json.dumps(facts, sort_keys=True))


def _call_ollama(prompt: str) -> object:
    payload = json.dumps({"model": OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json"}).encode()
    request = Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=float(os.environ.get("OLLAMA_TIMEOUT", "120"))) as response:
        body = json.loads(response.read().decode())
    raw = body.get("response", body)
    if isinstance(raw, str):
        raw = json.loads(raw)
    return raw


def draft_ticket(case: dict, version: str = "v1") -> dict:
    """Draft one ticket with one retry; return a failed marker if both attempts fail."""
    last_error = "unknown error"
    for attempt in range(2):
        try:
            return validate_ticket(_call_ollama(_prompt(case, version)))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError, OSError, URLError) as exc:
            last_error = str(exc)
            if attempt == 0:
                time.sleep(0.1)
    return {"status": "failed", "error": last_error}

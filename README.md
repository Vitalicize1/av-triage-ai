# av-triage-ai

The goal of `av-triage-ai` is to find where an object detector fails on self-driving data and use an LLM to draft clear, actionable bug tickets from those failures; this initial setup provides a small YOLO demo and test before any large dataset is downloaded.

## Setup

The project uses Python 3.11 in the local `venv/` environment. Activate it with `source venv/bin/activate`, install dependencies with `pip install -r requirements.txt`, and run the demo with `python src/detect_demo.py`.

## Run the demo

```bash
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000). The Flask app loads YOLOv8n once at startup and provides the Try it detector, evaluation results, triage queue, and JSON API.

The JSON API can be tried at `GET /api/detect?example=london_bus.jpg&threshold=0.25`.

## LLM ticket drafting

Install [Ollama](https://ollama.com/download/mac), launch it, and pull the free local model:

```bash
ollama pull llama3.2:3b
```

The project defaults to `llama3.2:3b`; set `OLLAMA_MODEL` to use another local model. Run the ticket evaluator with `python src/eval_llm.py`. It prepares 20 varied misses in `docs/llm_cases.json`, stores editable review labels in `docs/llm_labels.json`, compares `ticket_v1.txt` and `ticket_v2.txt`, and caches the latest drafts in `docs/llm_tickets.json` so the Flask triage pages work without Ollama running.

The prompt is the instruction and small set of facts sent to the model. We score the model against human-reviewed labels to measure whether its classifications are reliable instead of trusting fluent-sounding text. Version 2 adds definitions for each suspected cause, making the categories less ambiguous than version 1.

Review the generated labels before treating the scores as ground truth; the comparison is documented in [docs/llm_eval.md](docs/llm_eval.md).

## Batch triage workflow

```bash
source venv/bin/activate
python src/download_samples.py
python src/batch_detect.py
python src/summarize.py
pytest -q
```

The batch workflow downloads a small, openly licensed sample set, records each source in `data/samples/SOURCES.md`, writes one detection per row to `outputs/detections.csv`, saves annotated images, and flags low-confidence detections as failure candidates.

## Data: nuScenes v1.0-mini

nuScenes is a large-scale autonomous-driving dataset with synchronized camera, lidar, radar, calibration, pose, and annotated 3D object data. For this project, download the **nuScenes v1.0-mini** archive from the [nuScenes download page](https://www.nuscenes.org/download) after registering and accepting the non-commercial Terms of Use, then place `v1.0-mini.tgz` in `~/Downloads`.

Extract and explore the mini split with:

```bash
mkdir -p data/nuscenes
tar -xzf ~/Downloads/v1.0-mini.tgz -C data/nuscenes
python src/nuscenes_explore.py
python src/nuscenes_gt.py
pytest -q
```

`nuscenes_explore.py` reports the scene/sample counts and marks descriptions containing night or rain conditions. `nuscenes_gt.py` projects eligible CAM_FRONT 3D annotations into 2D boxes, writes `outputs/gt_boxes.csv`, and saves five labeled previews in `outputs/gt_preview/`; all dataset and generated output files remain ignored by Git.

## Evaluation

After generating `outputs/gt_boxes.csv`, compare YOLOv8n with the nuScenes labels:

```bash
python src/nuscenes_gt.py --min-box-area 0
python src/evaluate.py
pytest -q tests/test_evaluate.py tests/test_nuscenes_gt.py
```

The evaluator uses confidence 0.25, matches same-class boxes at IoU 0.5, reports both labeled and class-agnostic vehicle recall, writes `outputs/matches.csv` and `outputs/false_positives.csv`, saves recall charts, and writes the 10 closest fully visible and mostly in-frame misses to `outputs/worst_misses/`.

## Results

The published evaluation report is in [docs/RESULTS.md](docs/RESULTS.md).
The first hand-written ticket is [docs/tickets/001-night-close-dark-car.md](docs/tickets/001-night-close-dark-car.md), based on the close night-scene car evidence.
The LLM ticket evaluation is [docs/llm_eval.md](docs/llm_eval.md), with review cases in [docs/llm_cases.json](docs/llm_cases.json).

![Recall by class](docs/recall_by_class.png)

![Recall by distance](docs/recall_by_distance.png)


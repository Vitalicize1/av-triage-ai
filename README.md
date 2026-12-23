# av-triage-ai

The goal of `av-triage-ai` is to find where an object detector fails on self-driving data and use an LLM to draft clear, actionable bug tickets from those failures; this initial setup provides a small YOLO demo and test before any large dataset is downloaded.

## Setup

The project uses Python 3.11 in the local `venv/` environment. Activate it with `source venv/bin/activate`, install dependencies with `pip install -r requirements.txt`, and run the demo with `python src/detect_demo.py`.


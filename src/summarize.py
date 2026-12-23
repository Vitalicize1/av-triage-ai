"""Summarize detections.csv and flag low-confidence failure candidates."""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summarize(csv_path: Path, threshold: float = 0.4) -> dict:
    df = pd.read_csv(csv_path)
    counts = df["class_name"].value_counts()
    avg_conf = df.groupby("class_name")["confidence"].mean().round(3).sort_values()
    low = df[df["confidence"] < threshold].sort_values("confidence")

    print("\n=== Detections per class ===")
    print(counts.to_string())
    print("\n=== Average confidence per class (lowest first) ===")
    print(avg_conf.to_string())
    print(f"\n=== Possible failure cases: confidence < {threshold} ({len(low)}) ===")
    print("None" if low.empty else low[["image", "class_name", "confidence", "box_area"]].to_string(index=False))

    chart = csv_path.parent / "class_counts.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot.bar(ax=ax, color="#3b6ea5")
    ax.set_title("Detections per class")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(chart, dpi=150)
    plt.close(fig)
    print(f"\nSaved chart to {chart}")
    return {"counts": counts, "avg_conf": avg_conf, "low": low}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="outputs/detections.csv")
    ap.add_argument("--threshold", type=float, default=0.4)
    args = ap.parse_args()
    summarize(Path(args.csv), args.threshold)


if __name__ == "__main__":
    main()


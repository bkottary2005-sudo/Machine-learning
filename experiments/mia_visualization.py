"""Plot the current membership-inference diagnostic, not legacy placeholders."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "results" / "privacy" / "mia_black_box_results.csv"
OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "privacy"
    / "mia_black_box_visualization.png"
)


def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Membership diagnostic is missing: {INPUT_PATH}")

    data = pd.read_csv(INPUT_PATH)
    required = {"attack_accuracy", "attack_auc"}
    if data.empty or not required.issubset(data.columns):
        raise ValueError("Membership diagnostic has an invalid or empty schema.")

    scores = data.loc[0, ["attack_accuracy", "attack_auc"]].to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Membership diagnostic scores must be finite probabilities.")

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(
        ["Attack accuracy (diagnostic)", "ROC-AUC (diagnostic)"],
        scores,
        color=["#07966A", "#2B7A78"],
    )
    axis.axhline(0.5, color="#64748B", linestyle="--", label="Random baseline")
    axis.set_title("Membership-Inference Diagnostic Only")
    axis.set_ylabel("Score")
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=10)
    axis.legend()
    figure.text(
        0.5,
        0.01,
        "Different temporal member/non-member periods; not a privacy guarantee.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, dpi=300)
    plt.close(figure)
    print(f"Saved diagnostic visualization: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Plot CNN training curves from the history.csv written by train_gtsrb_cnn.py.

Run:  python plot_cnn_history.py --run-dir cnn_runs/run_20261204_013118_957804
Saves training_curves.png in the same folder.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=Path("cnn_runs/run_20261204_013118_957804"))
    args = parser.parse_args()

    history = pd.read_csv(args.run_dir / "history.csv")
    best = history.loc[history["val_macro_f1"].idxmax()]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(history["epoch"], history["train_accuracy"] * 100, marker="o", label="Training")
    left.plot(history["epoch"], history["val_accuracy"] * 100, marker="o", label="Validation")
    left.set_title("Training and validation accuracy")
    left.set_xlabel("Epoch")
    left.set_ylabel("Accuracy (%)")
    left.legend()

    right.plot(history["epoch"], history["val_macro_f1"], marker="o", color="tab:orange")
    right.scatter([best["epoch"]], [best["val_macro_f1"]], s=120, facecolors="none", edgecolors="black",
                  label=f"Selected: epoch {int(best['epoch'])} ({best['val_macro_f1']:.4f})")
    right.set_title("Validation macro-F1")
    right.set_xlabel("Epoch")
    right.set_ylabel("Macro-F1")
    right.legend()

    for ax in (left, right):
        ax.set_xticks(history["epoch"])
        ax.grid(alpha=0.3)
    plt.tight_layout()
    out = args.run_dir / "training_curves.png"
    plt.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

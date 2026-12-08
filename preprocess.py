"""Preprocess GTSRB once and save it for every model in the project.

Reuses read_annotations, make_split and SignImages from train_gtsrb_cnn.py, so the
crop, resize and track-based train/validation split are identical to the CNN's.

Install:  python -m pip install numpy pandas pillow scikit-learn matplotlib
Run:      python preprocess.py --data-dir "/path/to/GTSRB"

--data-dir is the folder that contains Train.csv, Test.csv, Train/ and Test/.

Outputs (in --out-dir, default data/):
  gtsrb_32.npz      images (uint8, N x 32 x 32 x 3) and labels for train / val / test
  gtsrb_split.csv   every training image with its Track and Split columns
  eda/              class counts, image-size and brightness statistics and figures

Load the result in any analysis with:
  from gtsrb_data import load_gtsrb
  X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb()
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_gtsrb_cnn import IMAGE_SIZE, NUM_CLASSES, SignImages, make_split, read_annotations


def to_array(data_dir, rows, name):
    """Crop and resize every image exactly as the CNN does (no augmentation)."""
    dataset = SignImages(data_dir, rows, augment=False)
    images = np.empty((len(dataset), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    labels = np.empty(len(dataset), dtype=np.int64)
    for i in range(len(dataset)):
        pixels, label = dataset[i]  # float32, 3 x 32 x 32, values in [0, 1]
        images[i] = np.rint(pixels.transpose(1, 2, 0) * 255).astype(np.uint8)
        labels[i] = label
        if (i + 1) % 5000 == 0 or i + 1 == len(dataset):
            print(f"  {name}: {i + 1:,}/{len(dataset):,} images", flush=True)
    return images, labels


def run_eda(split, test, arrays, eda_dir):
    """Save the dataset statistics and figures used in the README and slides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eda_dir.mkdir(parents=True, exist_ok=True)

    # 1. Images per class in each split.
    counts = pd.DataFrame({
        "train": split.loc[split["Split"] == "train", "ClassId"].value_counts(),
        "validation": split.loc[split["Split"] == "validation", "ClassId"].value_counts(),
        "test": test["ClassId"].value_counts(),
    }).reindex(range(NUM_CLASSES), fill_value=0)
    counts.index.name = "ClassId"
    counts.to_csv(eda_dir / "class_counts.csv")

    full_train = counts["train"] + counts["validation"]
    ax = full_train.plot(kind="bar", figsize=(11, 4), color="#4a7fb5", width=0.8)
    ax.set_title("Training images per class (Train.csv)")
    ax.set_xlabel("Class ID")
    ax.set_ylabel("Number of images")
    ax.tick_params(axis="x", labelsize=7)
    plt.tight_layout()
    plt.savefig(eda_dir / "class_counts.png", dpi=200)
    plt.close()

    # 2. Original image sizes, before resizing to 32 x 32.
    sizes = {}
    if {"Width", "Height"} <= set(split.columns):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(split["Width"], bins=50, alpha=0.6, label="Width")
        ax.hist(split["Height"], bins=50, alpha=0.6, label="Height")
        ax.set_title("Original image sizes (training images)")
        ax.set_xlabel("Pixels")
        ax.set_ylabel("Number of images")
        ax.legend()
        plt.tight_layout()
        plt.savefig(eda_dir / "image_sizes.png", dpi=200)
        plt.close()
        sizes = {"min_side": int(split[["Width", "Height"]].min().min()),
                 "max_side": int(split[["Width", "Height"]].max().max()),
                 "median_width": float(split["Width"].median()),
                 "median_height": float(split["Height"].median())}

    # 3. Brightness: mean pixel value of each cropped 32 x 32 sign.
    brightness = arrays["X_train"].reshape(len(arrays["X_train"]), -1).mean(axis=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(brightness, bins=50, color="#b5651d")
    ax.set_title("Brightness of cropped training signs")
    ax.set_xlabel("Mean pixel value (0 = black, 255 = white)")
    ax.set_ylabel("Number of images")
    plt.tight_layout()
    plt.savefig(eda_dir / "brightness.png", dpi=200)
    plt.close()

    # 4. One example sign per class.
    fig, axes = plt.subplots(5, 9, figsize=(11, 6.5))
    for label, ax in enumerate(axes.flat):
        ax.axis("off")
        if label < NUM_CLASSES:
            index = np.flatnonzero(arrays["y_train"] == label)[0]
            ax.imshow(arrays["X_train"][index])
            ax.set_title(str(label), fontsize=8)
    fig.suptitle("One cropped 32 x 32 example per class")
    plt.tight_layout()
    plt.savefig(eda_dir / "examples.png", dpi=200)
    plt.close()

    summary = {
        "classes": NUM_CLASSES,
        "images": {"train": int(len(arrays["y_train"])), "validation": int(len(arrays["y_val"])),
                   "test": int(len(arrays["y_test"]))},
        "tracks": {s: int(split.loc[split["Split"] == s, "Track"].nunique())
                   for s in ("train", "validation")},
        "tracks_shared_by_train_and_validation": int(len(
            set(split.loc[split["Split"] == "train", "Track"])
            & set(split.loc[split["Split"] == "validation", "Track"]))),
        "images_per_class_in_Train_csv": {"min": int(full_train.min()), "max": int(full_train.max()),
                                          "fewest_classes": full_train[full_train == full_train.min()].index.tolist(),
                                          "most_class": int(full_train.idxmax())},
        "original_size": sizes,
        "brightness_mean_pixel": {"min": float(brightness.min()), "median": float(np.median(brightness)),
                                  "max": float(brightness.max()),
                                  "share_below_50": float((brightness < 50).mean())},
    }
    (eda_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Folder containing Train.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="Where to save the outputs")
    parser.add_argument("--val-fraction", type=float, default=0.20, help="Fraction of tracks per class")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Same split as train_gtsrb_cnn.py with the same --val-fraction and --seed.
    split = make_split(read_annotations(args.data_dir / "Train.csv"), args.val_fraction, args.seed)
    test = read_annotations(args.data_dir / "Test.csv")
    split.to_csv(args.out_dir / "gtsrb_split.csv", index=False)

    train_rows = split.loc[split["Split"] == "train"]
    val_rows = split.loc[split["Split"] == "validation"]
    print("Cropping and resizing images to 32 x 32 ...", flush=True)
    X_train, y_train = to_array(args.data_dir, train_rows, "train")
    X_val, y_val = to_array(args.data_dir, val_rows, "validation")
    X_test, y_test = to_array(args.data_dir, test, "test")

    arrays = dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test,
                  track_train=train_rows["Track"].to_numpy(dtype=str),
                  track_val=val_rows["Track"].to_numpy(dtype=str))
    np.savez_compressed(args.out_dir / "gtsrb_32.npz", **arrays)
    print(f"Saved {args.out_dir / 'gtsrb_32.npz'}", flush=True)

    summary = run_eda(split, test, arrays, args.out_dir / "eda")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

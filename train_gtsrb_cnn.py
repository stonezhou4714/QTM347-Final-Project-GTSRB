"""Train a small PyTorch CNN on the GTSRB download with Train.csv and Test.csv.

Install:  python -m pip install torch numpy pandas pillow scikit-learn
Train:    python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB"
Split:    python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --mode split
Test:     python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --mode test

Paths in the CSVs are relative to --data-dir. Outputs go in cnn_run/ by default.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.metrics import accuracy_score, f1_score


NUM_CLASSES = 43
IMAGE_SIZE = 32
SAMPLE_COLUMNS = ["Path", "Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2", "ClassId"]


def read_annotations(csv_path):
    if not csv_path.is_file():
        raise FileNotFoundError(f"Cannot find {csv_path}. Set --data-dir to the folder containing Train.csv.")
    rows = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = set(SAMPLE_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"{csv_path.name} is missing columns: {sorted(missing)}")
    rows["Path"] = rows["Path"].str.replace("\\", "/", regex=False)
    return rows


def make_split(rows, val_fraction, seed):
    """Sample whole sign tracks within each class, keeping every frame together."""
    rows = rows.copy()
    # Train/1/00001_00000_00017.png -> class 1, track 0, frame 17.
    names = rows["Path"].str.rsplit("/", n=1).str[-1]
    parts = names.str.extract(r"^(?P<label>[0-9]+)_(?P<track>[0-9]+)_(?P<frame>[0-9]+)\.[^.]+$")
    invalid = parts["label"].isna()
    if invalid.any():
        raise ValueError(f"Expected class_track_frame.png in Train.csv, found {names[invalid].iloc[0]}.")
    mismatch = parts["label"].astype(int) != rows["ClassId"]
    if mismatch.any():
        raise ValueError(f"Filename class disagrees with ClassId for {names[mismatch].iloc[0]}.")
    # Track numbers restart for every class. Frame numbers identify photos within a track.
    rows["Track"] = parts["label"].str.zfill(5) + "_" + parts["track"].str.zfill(5)
    rng = random.Random(seed)
    validation_tracks = set()
    for label, group in rows.groupby("ClassId", sort=True):
        tracks = sorted(group["Track"].unique())
        if len(tracks) < 2:
            raise ValueError(f"Class {label} needs at least two tracks for a train/validation split.")
        n_val = max(1, min(len(tracks) - 1, round(len(tracks) * val_fraction)))
        validation_tracks.update(rng.sample(tracks, n_val))
    rows["Split"] = np.where(rows["Track"].isin(validation_tracks), "validation", "train")
    return rows


class SignImages:
    """A map-style dataset. PyTorch's DataLoader stacks the returned arrays into tensors."""

    def __init__(self, root, rows, augment=False):
        self.root = root
        self.samples = list(rows[SAMPLE_COLUMNS].itertuples(index=False, name=None))
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, x1, y1, x2, y2, label = self.samples[index]
        with Image.open(self.root / path) as photo:
            # The CSV gives corner pixels. Pillow's crop excludes its right and bottom edges.
            box = (max(0, x1), max(0, y1), min(photo.width, x2 + 1), min(photo.height, y2 + 1))
            if box[0] >= box[2] or box[1] >= box[3]:
                raise ValueError(f"Invalid sign bounding box in {path}: {box}")
            sign = photo.convert("RGB").crop(box)
        sign = sign.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        if self.augment:
            # Small rotations and brightness changes preserve left/right arrow labels.
            sign = sign.rotate(random.uniform(-8, 8), resample=Image.Resampling.BILINEAR)
            sign = ImageEnhance.Brightness(sign).enhance(random.uniform(0.85, 1.15))
        pixels = np.asarray(sign, dtype=np.float32) / 255.0
        return np.ascontiguousarray(pixels.transpose(2, 0, 1)), int(label)


def build_cnn():
    from torch import nn

    def block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

    side = IMAGE_SIZE // 8  # Three pooling layers reduce 32 x 32 to 4 x 4.
    return nn.Sequential(
        block(3, 32), block(32, 64), block(64, 128),
        nn.Flatten(),
        nn.Linear(128 * side * side, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, NUM_CLASSES),  # CrossEntropyLoss takes raw class scores (logits).
    )


def run_epoch(model, loader, device, criterion, optimizer=None):
    import torch

    training = optimizer is not None
    model.train(training)  # False sets dropout and batch normalization to evaluation mode.
    total_loss = 0.0
    actual, predicted = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            actual.extend(labels.tolist())
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            predicted.extend(logits.detach().argmax(dim=1).cpu().tolist())
    return {
        "loss": total_loss / len(actual),
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=range(NUM_CLASSES),
                                   average="macro", zero_division=0)),
    }


def run_model(args, split=None):
    import torch
    from torch.utils.data import DataLoader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using {device}", flush=True)
    model = build_cnn().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    checkpoint = args.out_dir / "best_cnn.pt"

    def loader(rows, training=False):
        return DataLoader(SignImages(args.data_dir, rows, augment=training),
                          batch_size=args.batch_size, shuffle=training, num_workers=args.workers)

    if args.mode == "test":
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        test = read_annotations(args.data_dir / "Test.csv")
        scores = run_epoch(model, loader(test), device, criterion)
        print(f"Held-out test using epoch {saved['epoch']}: loss {scores['loss']:.4f}, "
              f"accuracy {scores['accuracy']:.2%}, macro-F1 {scores['macro_f1']:.4f}")
        return

    train_loader = loader(split.loc[split["Split"] == "train"], training=True)
    val_loader = loader(split.loc[split["Split"] == "validation"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_f1 = -1.0
    best_epoch = 0
    fields = ["epoch", "train_loss", "train_accuracy", "train_macro_f1",
              "val_loss", "val_accuracy", "val_macro_f1"]
    with (args.out_dir / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train = run_epoch(model, train_loader, device, criterion, optimizer)
            val = run_epoch(model, val_loader, device, criterion)
            writer.writerow({"epoch": epoch, **{f"train_{k}": v for k, v in train.items()},
                             **{f"val_{k}": v for k, v in val.items()}})
            stream.flush()
            if val["macro_f1"] > best_f1:
                best_f1, best_epoch = val["macro_f1"], epoch
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                            "val_macro_f1": best_f1, "seed": args.seed}, checkpoint)
            print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train['loss']:.4f}, "
                  f"acc {train['accuracy']:.2%} | val loss {val['loss']:.4f}, "
                  f"acc {val['accuracy']:.2%}, macro-F1 {val['macro_f1']:.4f}", flush=True)
    print(f"Best validation macro-F1 {best_f1:.4f} at epoch {best_epoch}. Saved {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Folder containing Train.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("cnn_run"), help="Run output folder")
    parser.add_argument("--mode", choices=["train", "split", "test"], default="train")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--val-fraction", type=float, default=0.20, help="Fraction of tracks per class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1.")
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0 or args.workers < 0:
        parser.error("Epochs, batch size, and learning rate must be positive. Workers can be zero.")
    if args.mode == "test":
        run_model(args)
        return

    split = make_split(read_annotations(args.data_dir / "Train.csv"), args.val_fraction, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    split.to_csv(args.out_dir / "gtsrb_split.csv", index=False)
    print(split.groupby("Split").agg(images=("Path", "size"), tracks=("Track", "nunique"),
                                     classes=("ClassId", "nunique")).to_string(), flush=True)
    if args.mode == "train":
        run_model(args, split)


if __name__ == "__main__":
    main()

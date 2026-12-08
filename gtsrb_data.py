"""Load the preprocessed GTSRB arrays made by preprocess.py.

Example (scikit-learn models such as KNN, random forest, boosting):

    from gtsrb_data import load_gtsrb
    X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb(flatten=True)
    # X_train has shape (31379, 3072): 32 x 32 pixels x 3 colors, values in [0, 1]

Options:
    flatten=True    one row per image (for scikit-learn); False keeps N x 32 x 32 x C
    grayscale=True  1 channel instead of 3 (1,024 features when flattened)
    scale=True      float32 in [0, 1]; False keeps uint8 0-255
"""

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "gtsrb_32.npz"


def _convert(images, flatten, grayscale, scale):
    x = images.astype(np.float32)
    if grayscale:
        # Standard luminance weights for RGB -> gray.
        x = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        x = x[..., None]
    if scale:
        x /= 255.0
    elif grayscale:
        x = np.rint(x).astype(np.uint8)
    else:
        x = images
    if flatten:
        x = x.reshape(len(x), -1)
    return x


def load_gtsrb(path=DEFAULT_PATH, flatten=False, grayscale=False, scale=True):
    """Return X_train, y_train, X_val, y_val, X_test, y_test."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python preprocess.py --data-dir /path/to/GTSRB")
    with np.load(path) as data:
        return tuple(
            _convert(data[name], flatten, grayscale, scale) if name.startswith("X") else data[name]
            for name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test")
        )


def load_tracks(path=DEFAULT_PATH):
    """Track id of each training and validation image, e.g. for grouped cross-validation."""
    with np.load(Path(path), allow_pickle=False) as data:
        return data["track_train"], data["track_val"]

## Data and preprocessing

### 1. Download the data
Download the GTSRB dataset from Kaggle:
<https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign>

Unzip it. The folder should contain `Train.csv`, `Test.csv`, `Meta.csv`, `Train/`, `Test/` and `Meta/`.

### 2. Install the packages
```bash
python -m pip install numpy pandas pillow scikit-learn matplotlib
```

### 3. Run the preprocessing (once, a few minutes)
```bash
python preprocess.py --data-dir "/path/to/GTSRB"
```

This writes:

| File | Contents |
|---|---|
| `data/gtsrb_32.npz` | All images cropped and resized to 32 × 32 RGB (uint8), with labels, for train / validation / test |
| `data/gtsrb_split.csv` | Every training image with its `Track` and `Split` columns |
| `data/eda/` | Class counts, image-size and brightness histograms, one example per class, `summary.json` |

`data/` is not committed to GitHub (the arrays are too large). Everyone runs step 3 locally.

### 4. Use the data in an analysis
```python
from gtsrb_data import load_gtsrb

# CNN: N x 32 x 32 x 3, values in [0, 1]
X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb()

# scikit-learn (KNN, random forest, boosting): one row per image
X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb(flatten=True)                  # 3,072 features
X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb(flatten=True, grayscale=True)  # 1,024 features
```

### What the preprocessing does
1. **Read the annotations** in `Train.csv` and `Test.csv`: image path, sign bounding box (`Roi.X1`–`Roi.Y2`) and class.
2. **Crop** each photo to its annotated bounding box, removing the background.
3. **Resize** the crop to 32 × 32 pixels (bilinear), keeping the 3 color channels.
4. **Split by track.** GTSRB records each physical sign as a track of about 30 consecutive frames. Within each class, 20% of the tracks go to validation and the rest to training (seed 42). All frames of a track stay on the same side, so the model is never validated on a near-copy of a training image.
5. **Scale** pixel values to [0, 1] when loading.

Data augmentation (small rotations of ±8° and brightness changes of ±15%) is applied only while training the CNN, in `train_gtsrb_cnn.py`. It is not stored in the cache. Images are never flipped, because flipping would turn a "keep left" sign into "keep right".

`preprocess.py` reuses `read_annotations`, `make_split` and `SignImages` from `train_gtsrb_cnn.py`, so the cached images and the split are identical to what the CNN uses.

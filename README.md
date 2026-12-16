# Traffic Sign Classification: PCA + KNN vs. a CNN on GTSRB

**Evan, Jaeyu, Ryan, and Yunshi** · DATASCI 347 · Fall 2026

> 📄 **Full project report** (Introduction, Setup, Results, Discussion, Conclusion, References): **[REPORT.md](REPORT.md)**
>
> This README explains how to run the code and summarizes the findings.

## Abstract

We classify 43 types of German traffic signs from cropped photos. A shared preprocessing pipeline crops each sign, resizes it to 32 × 32 RGB and splits the training data by *track*, so near-identical video frames never land in both training and validation. A course method, **PCA (200 components) + 3-nearest neighbors**, keeps 98.28% of the pixel variance but reaches only **53.67% test accuracy**. A small **CNN** reaches **98.27% accuracy and 0.9687 macro-F1** on the same 12,630 test images. All ten of the most frequent PCA + KNN errors read one speed limit as another: preserving variance did not preserve the small digit details that separate those classes.

## Main results

| Model | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: |
| PCA + KNN (200 components, K = 3) | 0.5115 | 53.67% | 0.4841 |
| CNN (epoch 18) | **0.9778** | **98.27%** | **0.9687** |

![Model comparison](results_comparison/model_comparison.png)

![The ten most frequent PCA + KNN errors](results_comparison/top_10_errors.png)

Details, parameter choices and the discussion of why the models differ are in [REPORT.md](REPORT.md).

## Repository structure

```
├── README.md                  # this file: how to run the code
├── REPORT.md                  # full project report
├── PREPROCESSING.md           # preprocessing details
├── preprocess.py              # crop, resize, track-based split, EDA → data/
├── gtsrb_data.py              # load_gtsrb(): load the preprocessed arrays in any script
├── train_gtsrb_pca_knn.py     # PCA + KNN: tune on validation, evaluate on test
├── train_gtsrb_cnn.py         # CNN: train, keep best epoch, evaluate on test
├── plot_cnn_history.py        # CNN training curves from history.csv
├── compare_models.py          # comparison tables and figures → results_comparison/
├── data/
│   ├── gtsrb_split.csv        # every training image with its Track and Split
│   └── eda/                   # class counts, image sizes, brightness, examples
├── pca_knn_run/               # PCA + KNN tuning, stage 1 (50–150 components)
├── pca_knn_extended/          # PCA + KNN tuning, stage 2 (150–500 components)
├── pca_knn_final/             # PCA + KNN final model (200 components, K = 1–30)
├── cnn_runs/run_20261204_013118_957804/   # CNN history, curves, best checkpoint
└── results_comparison/        # model comparison, class imbalance, common errors
```

## How to reproduce

**1. Get the data.** Download GTSRB from [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and unzip it. The folder contains `Train.csv`, `Test.csv`, `Train/` and `Test/`.

**2. Install the packages** (Python 3.10+):
```bash
python -m pip install numpy pandas pillow scikit-learn matplotlib torch
```

**3. Run the pipeline** from the repository folder, replacing the path with your GTSRB folder:
```bash
# Preprocess once (a few minutes): writes data/gtsrb_32.npz and data/eda/
python preprocess.py --data-dir "/path/to/GTSRB"

# PCA + KNN: tuning stages and final model
python train_gtsrb_pca_knn.py --components 50 100 150 --neighbors 1 3 5 7 9 --out-dir pca_knn_run
python train_gtsrb_pca_knn.py --components 150 200 300 500 --neighbors 1 3 5 7 9 --out-dir pca_knn_extended
python train_gtsrb_pca_knn.py --components 200 --neighbors 1 3 5 7 9 10 15 20 25 30 --out-dir pca_knn_final

# CNN: reproduce the reported test score from the saved checkpoint (no training needed)
python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --mode test --out-dir cnn_runs/run_20261204_013118_957804

# CNN: retrain from scratch (20 epochs; slow on a CPU) and plot its curves
python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --out-dir cnn_runs/my_run
python plot_cnn_history.py --run-dir cnn_runs/my_run

# Comparison tables and figures
python compare_models.py
```

All scripts use random seed 42. `data/gtsrb_32.npz` is not committed because of its size; the preprocessing step regenerates it.

**Using the preprocessed data in a new analysis:**
```python
from gtsrb_data import load_gtsrb

X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb(flatten=True)  # scikit-learn: 3,072 features per image
X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb()              # CNN: N × 32 × 32 × 3, values in [0, 1]
```

## Data and preprocessing in brief

| | Value |
| --- | --- |
| Classes | 43 |
| Training / validation / official test images | 31,379 / 7,830 / 12,630 |
| Tracks (physical signs) in training / validation | 1,046 / 261, none shared |
| Images per class in `Train.csv` | 210 to 2,250 |
| Original image size | 25 to 243 px wide, median 43 × 43 |
| Very dark crops (mean pixel < 50 of 255) | 27% |

Steps: crop to the annotated bounding box → resize to 32 × 32 RGB → split by track within each class (20% of tracks to validation) → scale pixels to [0, 1]. During CNN training only: rotations of ±8° and brightness changes of ±15%, no flips. See [PREPROCESSING.md](PREPROCESSING.md).

![Training images per class](data/eda/class_counts.png)

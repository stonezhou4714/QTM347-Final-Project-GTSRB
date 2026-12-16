# Traffic Sign Classification: PCA + KNN vs. a CNN on GTSRB

**Team:** Evan, Jaeyu, Ryan, Yunshi · DATASCI 347, Fall 2026

## Abstract

We classify 43 types of German traffic signs from small cropped photos. One shared preprocessing pipeline crops each sign, resizes it to 32 × 32 RGB and splits the training data **by track**, so near-identical video frames never appear in both training and validation. On this data, a course method (PCA with 200 components + 3-nearest neighbors) reaches **53.7% test accuracy and 0.484 macro-F1**, while a small convolutional neural network reaches **98.3% accuracy and 0.969 macro-F1**. PCA keeps 98.3% of the pixel variance yet loses most of what separates the classes: 41% of the KNN errors confuse one speed limit with another, and rare classes have much lower recall.

---

## Contents

- [Repository structure](#repository-structure)
- [How to reproduce](#how-to-reproduce)
- [1. Introduction](#1-introduction)
- [2. Setup](#2-setup)
- [3. Results](#3-results)
- [4. Discussion](#4-discussion)
- [5. Conclusion](#5-conclusion)
- [6. References](#6-references)

## Repository structure

```
├── preprocess.py              # crop, resize, track-based split, EDA → data/
├── gtsrb_data.py              # load_gtsrb(): load the preprocessed arrays in any script
├── train_gtsrb_pca_knn.py     # PCA + KNN: tune on validation, evaluate on test
├── train_gtsrb_cnn.py         # CNN: train, keep best epoch, evaluate on test
├── compare_models.py          # comparison tables and figures → results_comparison/
├── PREPROCESSING.md           # preprocessing details
├── data/
│   ├── gtsrb_split.csv        # every training image with its Track and Split
│   └── eda/                   # class counts, image sizes, brightness, examples
├── pca_knn_run/               # PCA + KNN tuning, stage 1 (50–150 components)
├── pca_knn_extended/          # PCA + KNN tuning, stage 2 (150–500 components)
├── pca_knn_final/             # PCA + KNN final model (200 components, K sweep)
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

# PCA + KNN (final configuration)
python train_gtsrb_pca_knn.py --components 200 --neighbors 1 3 5 7 9 10 15 20 25 30 --out-dir pca_knn_final

# CNN: reproduce the reported test score from the saved checkpoint (no training needed)
python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --mode test --out-dir cnn_runs/run_20261204_013118_957804

# CNN: retrain from scratch (20 epochs; slow on a CPU)
python train_gtsrb_cnn.py --data-dir "/path/to/GTSRB" --out-dir cnn_runs/my_run

# Comparison tables and figures
python compare_models.py
```

All scripts use random seed 42. `data/gtsrb_32.npz` is not committed because of its size; step 3 regenerates it.

---

## 1. Introduction

**a. The problem.** Given a photo of a traffic sign, predict which of 43 sign types it shows. The photos were taken from a moving car, so they vary in size, lighting, blur and viewing angle, and several classes look alike (for example the 30, 50, 60, 70 and 80 km/h speed limits).

**b. Why it matters.** Traffic sign recognition is part of driver-assistance and autonomous-driving systems. Mistakes carry real safety costs, and reading a 30 km/h sign as 80 km/h is worse than many other errors. The problem is also a standard benchmark for image classification.

**c. Our approach.** We compare a method from the course with a deep-learning model on exactly the same data:
- **PCA + KNN** (Lectures 2–3 and 16): flatten each 32 × 32 × 3 image to 3,072 pixel values, reduce it to a few hundred principal components, and classify by majority vote among the nearest training images.
- **A small CNN**: three convolution blocks that learn local features such as edges, shapes and digits.

**d. Why this comparison.** PCA + KNN is simple, needs no training beyond fitting PCA, and is easy to interpret, but it compares images pixel by pixel. CNNs are the standard for image classification; the best published results on GTSRB use committees of CNNs (99.46% accuracy, Cireşan et al., 2012). Our question is how far a course method can go and *why* it falls short.

**e. Key components and limitations.**
- A track-based train/validation split prevents leakage between nearly identical frames.
- Models are selected on validation macro-F1, so rare classes count as much as common ones.
- *Limitations:* we classify signs that are already cropped using the dataset's bounding boxes, so a real system would also need a detector. We did not correct the class imbalance. Random forests and boosting, listed in our proposal, were not completed.

## 2. Setup

### a. Dataset

[GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) (Stallkamp et al., 2012), via Kaggle.

| | Value |
|---|---|
| Classes | 43 |
| Labeled training images (`Train.csv`) | 39,209 |
| Official test images (`Test.csv`) | 12,630 |
| Images per class (`Train.csv`) | 210 to 2,250, about 11× apart |
| Fewest images | classes 0 (20 km/h), 19 (dangerous curve left), 37 (go straight or left): 210 each |
| Most images | class 2 (50 km/h): 2,250 |
| Original image size | 25 to 243 px per side, median 43 × 43 |
| Very dark images | 27% of cropped training signs have mean pixel value < 50 (of 255) |

![Training images per class](data/eda/class_counts.png)

![One example per class](data/eda/examples.png)

![Brightness of cropped training signs](data/eda/brightness.png)

### b. Preprocessing

Implemented in `preprocess.py`, which reuses the loading, cropping and splitting functions of `train_gtsrb_cnn.py`, so both models see identical data. Details are in [PREPROCESSING.md](PREPROCESSING.md).

1. **Crop** each photo to its annotated bounding box, removing the background.
2. **Resize** the crop to 32 × 32 pixels (bilinear), keeping the 3 color channels. Color helps: red rings, blue circles and triangles mark different sign families.
3. **Split by track.** GTSRB records each physical sign as a *track* of about 30 consecutive frames. A random split would put near-copies of the same sign in both training and validation and inflate validation scores. Within each class we sent 20% of the tracks to validation:

   | Split | Images | Tracks (physical signs) |
   |---|---|---|
   | Train | 31,379 | 1,046 |
   | Validation | 7,830 | 261 |
   | Test (official, untouched) | 12,630 | — |

   No track appears in both training and validation, and all 43 classes appear in both.
4. **Scale** pixel values from 0–255 to [0, 1].
5. **CNN only:** during training, random rotations of ±8° and brightness changes of ±15%. No flips, because a flip turns "keep left" into "keep right".

### c. Models and parameters

| | PCA + KNN | CNN |
|---|---|---|
| Input | 3,072 pixel values | 3 × 32 × 32 image |
| Model | PCA (randomized SVD) → KNN, Euclidean distance, majority vote | 3 conv blocks (32, 64, 128 filters; 3 × 3 conv, batch norm, ReLU, max pool) → dense 128 → dropout 0.3 → 43 classes |
| Tuned | components ∈ {50, 100, 150, 200, 300, 500}, K ∈ {1, 3, 5, 7, 9, 10, 15, 20, 25, 30} | epoch (best of 20) |
| Selected | 200 components, K = 3 | epoch 18 |
| Training | fit PCA on training set | AdamW, learning rate 0.001, weight decay 1e-4, batch 64, cross-entropy loss |
| Library | scikit-learn | PyTorch |

**Model selection:** highest macro-F1 on the validation set. **Evaluation:** accuracy and macro-F1 (plus macro precision and recall for KNN) on the official test set, used once.

**Computing environment:** a laptop CPU, no GPU. Fitting PCA on 31,379 images took about 27 seconds; predicting the 12,630 test images with KNN took about 1 second. CNN training took 20 epochs on the CPU.

## 3. Results

### a. Main results

| Model | Test accuracy | Test macro-F1 | Validation macro-F1 | Validation → test drop in macro-F1 |
|---|---|---|---|---|
| PCA + KNN | 53.67% | 0.484 | 0.511 | 2.73 points |
| CNN | **98.27%** | **0.969** | 0.978 | 0.91 points |

The CNN improves accuracy by 44.6 points and macro-F1 by 48.5 points. Its validation and test scores are close, so the track-based validation set gave a reliable estimate. For reference, the best published GTSRB result is 99.46% with an ensemble of 25 CNNs (Cireşan et al., 2012); our single small CNN is about 1.2 points below.

![Model comparison](results_comparison/model_comparison.png)

![CNN training curves](cnn_runs/run_20261204_013118_957804/training_curves.png)

**Where PCA + KNN fails.**
- **Similar classes:** 41% of its 5,851 test errors confuse one speed limit with another. The most common errors are 30 → 50 km/h (145 times), 50 → 60 km/h (133) and 30 → 70 km/h (113). These signs share the same red ring and differ only in a few digit pixels.
- **Rare classes:** recall rises with training-set size (correlation r = 0.34 across the 43 classes). Class 27 (pedestrians, 180 training images) has 0% test recall; class 24 (road narrows on the right, 210 images) has 4%.

![Most frequent misclassifications](results_comparison/top_10_errors.png)

![Class frequency vs. recall](results_comparison/class_imbalance.png)

### b. Supplementary results: parameter choices

**PCA components.** We tuned in three stages, each saved in its own folder:

| Stage | Folder | Components | K | Best validation macro-F1 |
|---|---|---|---|---|
| 1 | `pca_knn_run/` | 50, 100, 150 | 1, 3, 5, 7, 9 | 0.508 (150, K = 3) |
| 2 | `pca_knn_extended/` | 150, 200, 300, 500 | 1, 3, 5, 7, 9 | 0.513 (200, K = 3) |
| 3 | `pca_knn_final/` | 200 | 1–30 | 0.511 (200, K = 3) |

Gains stop after about 150–200 components: 200 components already keep 98.3% of the variance, and more components add mostly noise. The first component alone explains 52.9% of the variance, which most likely reflects overall image brightness.

![Explained variance](pca_knn_final/explained_variance.png)

**Number of neighbors.** K = 3 gave the best validation macro-F1 (0.5115), narrowly ahead of K = 1 (0.5107), which had slightly higher accuracy. Larger K was steadily worse (0.444 at K = 30): with up to 11× more images in large classes, a big neighborhood is outvoted by common signs, which hurts rare classes most.

![Validation tuning](pca_knn_final/validation_tuning.png)

**CNN epoch.** Validation accuracy passed 97% by epoch 2. Validation macro-F1 peaked at 0.978 in epoch 18 (accuracy 98.68%), and we kept that checkpoint.

## 4. Discussion

**Why PCA + KNN does poorly.** PCA keeps the directions of greatest *variance*, and in these images much of the variance comes from lighting and background, not from what distinguishes one sign from another. Keeping 98% of the variance therefore does not keep the class information. KNN then compares images pixel by pixel: a sign that is slightly shifted, rotated or darker is "far" from its own class, while two speed limits with the same red ring are "close". With 27% of the images very dark, lighting differences can easily outweigh the few pixels of a digit.

**Why the CNN does well.** Convolutions look at small neighborhoods, so the network learns edges, shapes and digits wherever they appear, and pooling makes it tolerant to small shifts. Brightness augmentation also teaches it to ignore lighting.

**Diagnosis and next steps.**
- *Supervised dimension reduction:* LDA (Lectures 4–5) finds up to 42 directions that separate the classes, unlike PCA. It is the most natural improvement within the course.
- *Lighting:* histogram equalization or per-image normalization before PCA should help KNN, which compares raw pixel values.
- *Class imbalance:* balanced sampling or class-weighted loss (Buda et al., 2018), and distance-weighted KNN.
- *Tree ensembles:* random forests and boosting (Lectures 13–15) were in our proposal and would complete the comparison.
- *Robustness:* test both models on darker, blurred or partly covered signs.
- *Detection:* a deployed system must first find the sign in the full road scene.

## 5. Conclusion

We built one preprocessing pipeline for GTSRB, with a track-based split that avoids leakage between video frames, and compared PCA + KNN with a small CNN on identical data. The CNN classified 98.3% of test signs correctly, against 53.7% for PCA + KNN. PCA kept 98.3% of the pixel variance but not the features that separate similar signs, and KNN struggled most with look-alike speed limits and rare classes. Supervised features, lighting normalization and imbalance-aware training are the clearest next steps.

## 6. References

- Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks, 32*, 323–332. https://doi.org/10.1016/j.neunet.2012.02.016
- Cireşan, D., Meier, U., Masci, J., & Schmidhuber, J. (2012). Multi-column deep neural network for traffic sign classification. *Neural Networks, 32*, 333–338. https://doi.org/10.1016/j.neunet.2012.02.023
- Buda, M., Maki, A., & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks, 106*, 249–259. https://doi.org/10.1016/j.neunet.2018.07.011
- GTSRB – German Traffic Sign Recognition Benchmark, Kaggle: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
- James, G., Witten, D., Hastie, T., & Tibshirani, R. *An Introduction to Statistical Learning* (course textbook): KNN, PCA, LDA, cross-validation.
- scikit-learn: https://scikit-learn.org · PyTorch: https://pytorch.org

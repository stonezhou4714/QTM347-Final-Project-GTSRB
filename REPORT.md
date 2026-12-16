# Project Report

**Classifying German traffic signs with PCA + KNN and a convolutional neural network**

**Evan, Jaeyu, Ryan, and Yunshi** · DATASCI 347 · Fall 2026

Code, repository structure and step-by-step instructions to reproduce every result: [README](./README.md).

## Abstract

We compared two ways to classify 43 types of German traffic signs. Principal component analysis (PCA) preserved 98.28% of the variation in pixel values, yet a k-nearest neighbors (KNN) classifier using those components achieved only 53.67% accuracy. A convolutional neural network (CNN) reached **98.27% accuracy and 0.9687 macro-F1** on the same 12,630 test images. All ten of the most common PCA + KNN mistakes involved confusing one speed limit with another, suggesting that overall visual similarity can obscure the small details that distinguish classes.

## 1. Introduction

A 30 km/h sign and a 50 km/h sign share a red border, a white background, and a zero. To display the correct limit, a driver-assistance system must distinguish the first digit even when the image is dark, blurry, or taken at an angle. Our project asks which image features help a classifier make that distinction.

We chose **PCA + KNN** as a baseline because signs in the same class often have similar colors and shapes. PCA reduces the number of values needed for each distance calculation. We expected the **CNN** to have an advantage on visually similar signs because it learns local patterns, such as curves and edges, from labeled examples. Cireşan et al. (2012) achieved high accuracy with an ensemble of neural networks. We investigated how well a single small CNN could perform on a CPU.

**Connection to the course.** The baseline combines two methods from DATASCI 347: KNN classification and the bias–variance trade-off in choosing K (Lectures 2–3), and PCA (Lecture 16). We tuned both models on a held-out validation set, following the validation-set approach to model selection (Lectures 6–7). The CNN goes beyond the lecture material and serves as a reference for how much a learned representation adds. Our proposal also listed random forests and boosting (Lectures 13–15); we did not complete them and list them under next experiments.

## 2. Experimental setup

### Dataset and preprocessing

We used the German Traffic Sign Recognition Benchmark (GTSRB) from Stallkamp et al. (2012). The version we downloaded from Kaggle contains **51,839 labeled images** across 43 classes. Of the 39,209 original training images, 2,250 showed a 50 km/h sign. The 20 km/h sign, the dangerous left curve warning, and the straight-or-left sign each appeared in just 210 images.

![Training images per class](data/eda/class_counts.png)

The original training images ranged from 25 to 243 pixels wide. We cropped each sign using the bounding-box coordinates in the CSV files, resized the crop to 32 × 32 RGB pixels, and divided pixel values by 255. About 27% of the training crops had a mean pixel value below 50 on the original 0–255 scale.

![One cropped 32 × 32 example per class](data/eda/examples.png)

![Brightness of cropped training signs](data/eda/brightness.png)

`preprocess.py` performs these steps once and saves the result, reusing the cropping and splitting code of the CNN script, so both models see identical images and splits. [PREPROCESSING.md](./PREPROCESSING.md) describes the pipeline in detail.

### Training and validation split by sign track

Each *track* contains about 30 frames of one physical sign. A random split by image could put nearly identical frames into training and validation. We grouped frames by class and track, then sampled about 20% of the tracks within each class for validation using seed 42. Track numbers restart in each class, so we used both the class ID and the track number to identify a sequence.

| Split | Images | Tracks | Purpose |
| --- | ---: | ---: | --- |
| Training | 31,379 | 1,046 | Fit the models |
| Validation | 7,830 | 261 | Choose the PCA and KNN settings and the CNN checkpoint |
| Official test | 12,630 | — | Evaluate the selected models |

All three splits contained all 43 classes. We verified that training and validation shared **zero tracks**.

### PCA + KNN

We flattened each image into 3,072 pixel values. PCA projects the data onto directions that capture the most variation. The selected 200 components reduced the number of features by **93.49%**. KNN found the three closest training examples by Euclidean distance in that space and predicted the class with the most votes. Each neighbor had one vote.

### CNN

Each block applied a 3 × 3 convolution with stride 1 and padding 1, followed by batch normalization, ReLU, and 2 × 2 max pooling. Each filter produced one feature map. Pooling halved its height and width after each block.

| Stage | Filters | Output per image, channels × height × width |
| --- | ---: | ---: |
| RGB input | — | 3 × 32 × 32 |
| Block 1 | 32 | 32 × 16 × 16 |
| Block 2 | 64 | 64 × 8 × 8 |
| Block 3 | 128 | 128 × 4 × 4 |

We flattened the final maps into 2,048 values and passed them through a 128-unit fully connected layer, ReLU, and 30% dropout. The output layer produced one score for each of the 43 classes.

We trained in PyTorch for 20 epochs with batches of 64 images. AdamW minimized cross-entropy loss with a learning rate of 0.001 and weight decay of 0.0001. During CNN training only, we rotated images by up to 8° in either direction and varied brightness by up to 15%. These changes simulated modest differences in camera angle and lighting while preserving the sign’s meaning.

### Computing environment

All experiments ran on a laptop CPU without a GPU, using Python with NumPy, pandas, Pillow, scikit-learn and PyTorch. Fitting PCA on the 31,379 training images took about 27 seconds, and KNN predicted all 12,630 test images in about 1 second. Every script uses random seed 42.

### Evaluation metrics

**Accuracy** is the fraction of images classified correctly. It gives each image equal weight. **Macro-F1** gives each class equal weight, which makes poor performance on rare signs easier to see. We used validation macro-F1 to select both models.

For the 30 km/h class, *precision* measures how often a prediction of 30 km/h was correct. *Recall* measures the fraction of actual 30 km/h signs the model identified. We calculated each class’s F1 score as the harmonic mean of precision and recall, assigning zero when both were zero. We then averaged the F1 scores across all 43 classes. We also tracked the CNN’s cross-entropy loss, which penalizes confident mistakes more heavily.

The [repository README](./README.md) provides instructions for running the experiments.

## 3. Results

### Performance on held-out images

| Selected model | Validation macro-F1 | Test accuracy | Test macro-F1 |
| --- | ---: | ---: | ---: |
| PCA + KNN, 200 components and 3 neighbors | 0.5115 | 53.67% | 0.4841 |
| CNN, epoch 18 | **0.9778** | **98.27%** | **0.9687** |

The CNN improved test accuracy by **44.60 percentage points**. Expressed as percentages, the test macro-F1 scores were 96.87% and 48.41%, a **48.46 percentage-point gap**. From validation to test, macro-F1 fell by about 0.9 percentage points for the CNN and 2.7 points for PCA + KNN.

![Test accuracy and macro-F1 of both models](results_comparison/model_comparison.png)

### Hyperparameter and checkpoint selection

**PCA + KNN.** We evaluated 35 distinct combinations of component counts and neighborhood sizes. We tried 50, 100, 150, 200, 300, and 500 components. With 200 components, the final comparison covered 1, 3, 5, 7, 9, 10, 15, 20, 25, and 30 neighbors. One neighbor gave slightly higher validation accuracy, but three neighbors gave the highest macro-F1 in this comparison. As the neighborhood grew to 30, macro-F1 fell to about 0.44. A wider neighborhood may have included more signs with similar borders and different digits. For the rarest classes, a wider neighborhood also draws in more images from common classes, which can outvote the few correct neighbors.

The search ran in three stages, saved in `pca_knn_run/` (50–150 components), `pca_knn_extended/` (150–500 components) and `pca_knn_final/` (200 components, all neighborhood sizes). Validation macro-F1 stopped improving at around 150–200 components; the first component alone explained 52.9% of the variance.

![Cumulative variance explained by the principal components](pca_knn_final/explained_variance.png)

![Validation macro-F1 by number of neighbors](pca_knn_final/validation_tuning.png)

**CNN.** Validation accuracy passed 97% by epoch 2. Validation accuracy and macro-F1 peaked at different epochs.

| Epoch | Training accuracy | Validation accuracy | Validation macro-F1 | Validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 17 | 99.26% | **98.72%** | 0.9756 | 0.0587 |
| 18 | 99.31% | 98.68% | **0.9778** | 0.0596 |
| 20 | 99.45% | 98.61% | 0.9758 | 0.0593 |

We selected epoch 18 because it had the highest validation macro-F1. Its test accuracy was 0.41 percentage points below its validation accuracy, and cross-entropy loss rose from 0.0596 to 0.0898.

![CNN training and validation curves over 20 epochs](cnn_runs/run_20261204_013118_957804/training_curves.png)

### Which signs did PCA + KNN confuse?

All ten of the most frequent error pairs involved one speed limit being read as another. For example, the baseline labeled more than a third of all 30 km/h signs as either 50 or 70 km/h. The percentages below use all test images of each true speed limit as the denominator.

| True limit | Test images | Incorrect predictions shown | Share of the class in these errors |
| --- | ---: | --- | ---: |
| 30 km/h | 720 | 50 km/h (145), 70 km/h (113) | 258 of 720 (35.8%) |
| 50 km/h | 750 | 60 km/h (133), 30 km/h (106), 70 km/h (101) | 340 of 750 (45.3%) |

Beyond the top ten pairs, 41% of all 5,851 PCA + KNN test errors read one speed limit as another.

![The ten most frequent PCA + KNN error pairs](results_comparison/top_10_errors.png)

Across the 43 classes, training frequency and PCA + KNN test recall had a modest positive correlation (**r = 0.341**). The pedestrian warning sign (class 27) had 180 training images after the split, and the baseline correctly identified **0 of its 60 test images**. Yet the 50 km/h sign had the most training images and still accounted for hundreds of mistakes. Class frequency alone cannot explain the error pattern.

![Training images per class vs. PCA + KNN test recall](results_comparison/class_imbalance.png)

## 4. Discussion

### Why did the models differ?

PCA retained **98.28% of the variance** with 200 components. Brightness and the position of a circular border can affect many pixels, while the stroke that distinguishes a 3 from a 5 occupies a small area. A projection can preserve most of the overall variation even when distances in that projection give too little weight to the distinguishing stroke. The CNN could learn to emphasize such local details because the class labels guided its filters.

The comparison measures the combined effect of the model, its input representation, and its training procedure. Only the CNN used rotation and brightness augmentation. Training it again without augmentation on the same split would help quantify how much that step contributed. We also used one track split, so we cannot estimate how much the scores would vary across splits.

### Comparison with published work

Cireşan et al. (2012) reported **99.46% accuracy** on GTSRB using 25 networks across five preprocessing methods. Our single CNN scored 1.19 percentage points lower. Their networks used 48 × 48 inputs, while ours used 32 × 32 crops. The difference in accuracy reflects several design choices, so this comparison cannot isolate the benefit of ensembling.

### Limitations and next experiments

- **Rare signs.** Following Buda et al. (2018), we would test more frequent sampling of underrepresented classes. We would also try class-weighted loss and compare per-class recall and macro-F1 across several track splits.
- **Road conditions.** We would compare recall for dark and bright crops, then collect additional test examples across weather conditions and viewing angles. A full road-scene application would also need a detector to locate each sign before classification.
- **Unequal error costs.** A missed STOP sign lowers STOP recall and could leave a driver without a warning. A false STOP alert lowers STOP precision and could prompt unnecessary braking. These are hypothetical consequences. We would ask road-safety experts to assign a cost to each true and predicted class pair, with zero cost for correct labels. Multiplying each confusion-matrix count by its cost, summing the products, and dividing by the total number of images would give an average cost per image.
- **Supervised features for the baseline.** PCA ignores the labels. Linear discriminant analysis (Lectures 4–5) instead finds up to 42 directions that separate the 43 classes, and could keep the small digit differences that PCA discards.
- **Lighting.** With about 27% of crops very dark, histogram equalization or per-image normalization before PCA could stop brightness from dominating KNN's distances.
- **Tree ensembles.** Random forests and boosting (Lectures 13–15), planned in our proposal, would complete the comparison between course methods and the CNN.

## 5. Conclusion

Our single CNN classified 98.27% of held-out signs correctly. The clearest lesson came from the speed limits. PCA preserved nearly all pixel variance, yet KNN often confused signs that differed in one digit. For this task, learning local features from labeled images gave the strongest results. Testing rare classes and measuring errors in full road scenes would tell us how well that advantage carries over to a driver-assistance setting.

## 6. References

1. Kaggle. [GTSRB – German Traffic Sign Recognition Benchmark](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). Images, class labels, and bounding-box annotations used in this project.
2. Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). [Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition](https://doi.org/10.1016/j.neunet.2012.02.016). *Neural Networks, 32*, 323–332.
3. Cireşan, D., Meier, U., Masci, J., & Schmidhuber, J. (2012). [Multi-column deep neural network for traffic sign classification](https://doi.org/10.1016/j.neunet.2012.02.023). *Neural Networks, 32*, 333–338.
4. Buda, M., Maki, A., & Mazurowski, M. A. (2018). [A systematic study of the class imbalance problem in convolutional neural networks](https://doi.org/10.1016/j.neunet.2018.07.011). *Neural Networks, 106*, 249–259.
5. James, G., Witten, D., Hastie, T., & Tibshirani, R. *An Introduction to Statistical Learning* (course textbook): KNN, PCA, LDA and validation-set model selection.
6. [scikit-learn](https://scikit-learn.org) and [PyTorch](https://pytorch.org), the libraries used for PCA, KNN and the CNN.

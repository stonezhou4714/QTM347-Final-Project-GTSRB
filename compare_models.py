
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("results_comparison", exist_ok=True)

# 1. Load existing model results

knn = pd.read_csv("pca_knn_final/model_metrics.csv")
predictions = pd.read_csv("pca_knn_final/test_predictions.csv")
variance = pd.read_csv("pca_knn_final/explained_variance.csv")
class_counts = pd.read_csv("data/eda/class_counts.csv")

# 2. Compare classification performance

# Calculate PCA + KNN accuracy from test predictions
knn_accuracy = np.mean(
    predictions["y_true"] == predictions["y_pred"]
)

# CNN metrics obtained from completed CNN evaluation
cnn_accuracy = 0.9827
cnn_f1 = 0.9687

comparison = pd.DataFrame({
    "Model": ["PCA + KNN", "CNN"],
    "Accuracy": [knn_accuracy, cnn_accuracy],
    "Macro F1": [knn["macro_f1"].iloc[0], cnn_f1]
})

# Calculate classification error rate
comparison["Error Rate"] = 1 - comparison["Accuracy"]

print("Model Comparison:")
print(comparison.round(4))

comparison.to_csv(
    "results_comparison/model_comparison.csv",
    index=False
)

# Visualize model performance

metrics = ["Accuracy", "Macro F1"]

# Extract scores from the existing comparison dataframe
pca_scores = comparison.loc[
    comparison["Model"] == "PCA + KNN", metrics
].values.flatten() * 100

cnn_scores = comparison.loc[
    comparison["Model"] == "CNN", metrics
].values.flatten() * 100

x = np.arange(len(metrics))
width = 0.32

fig, ax = plt.subplots(figsize=(8, 5))

bars1 = ax.bar(
    x - width/2, pca_scores, width,
    label="PCA + KNN", color="#247b75"
)

bars2 = ax.bar(
    x + width/2, cnn_scores, width,
    label="CNN", color="#e4a15b"
)

# Add percentage labels
ax.bar_label(bars1, fmt="%.2f%%", padding=5,
             fontsize=12, fontweight="bold")

ax.bar_label(bars2, fmt="%.2f%%", padding=5,
             fontsize=12, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.set_ylim(0, 110)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])

# Simplify graph appearance
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
ax.tick_params(axis="both", length=0)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.08),
    ncol=2,
    frameon=False,
    fontsize=12
)

plt.tight_layout()
plt.savefig(
    "results_comparison/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# 3. Compare validation and test performance

generalization = pd.DataFrame({
    "Model": ["PCA + KNN", "CNN"],
    "Validation F1": [
        knn["validation_macro_f1"].iloc[0], 0.9778
    ],
    "Test F1": [
        knn["macro_f1"].iloc[0], cnn_f1
    ]
})

generalization["F1 Gap"] = (
    generalization["Validation F1"]
    - generalization["Test F1"]
)

print("\nValidation and Test Performance:")
print(generalization.round(4))

generalization.to_csv(
    "results_comparison/generalization.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(8, 6))

generalization.set_index("Model")[
    ["Validation F1", "Test F1"]
].plot(kind="bar", ax=ax)

ax.set_ylabel("Macro F1")
ax.set_title("Validation vs. Test Performance")
ax.set_ylim([0, 1.1])
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results_comparison/generalization.png")
plt.close()


# 4. Examine class imbalance for PCA + KNN

predictions["correct"] = (
    predictions["y_true"] == predictions["y_pred"]
)

class_performance = (
    predictions.groupby("y_true")["correct"]
    .mean()
    .reset_index()
)

class_performance.columns = ["ClassId", "Recall"]

class_analysis = pd.merge(
    class_counts, class_performance, on="ClassId"
)

# Relationship between training frequency and recall
correlation = class_analysis["train"].corr(
    class_analysis["Recall"]
)

print("\nCorrelation between training frequency and recall:")
print(correlation)

fig, ax = plt.subplots(figsize=(8, 6))

ax.scatter(class_analysis["train"], class_analysis["Recall"])
ax.set_xlabel("Number of Training Images")
ax.set_ylabel("Recall")
ax.set_title("Class Frequency vs. PCA + KNN Recall")
ax.set_ylim([0, 1.05])
plt.tight_layout()
plt.savefig("results_comparison/class_imbalance.png")
plt.close()

class_analysis.to_csv(
    "results_comparison/class_analysis.csv",
    index=False
)

# Identify the five classes with the lowest recall
print("\nFive Worst Performing Classes:")
print(class_analysis.sort_values("Recall").head(5))


# 5. Identify the most frequent classification errors

incorrect = predictions[
    predictions["y_true"] != predictions["y_pred"]
]

common_errors = (
    incorrect.groupby(["y_true", "y_pred"])
    .size()
    .reset_index(name="Count")
    .sort_values("Count", ascending=False)
)

print("\nMost Frequent Classification Errors:")
print(common_errors.head(10))

common_errors.to_csv(
    "results_comparison/common_errors.csv",
    index=False
)


# 6. Examine cumulative variance explained by PCA

selected_components = int(knn["components"].iloc[0])

retained = variance.loc[
    variance["components"] == selected_components,
    "cumulative_variance"
]

if not retained.empty:
    print("\nNumber of components:", selected_components)
    print("Variance retained:", retained.iloc[0])
    print("Variance discarded:", 1 - retained.iloc[0])
else:
    print("\nSelected component count not found in variance file.")

# 7. Ten classes with the lowest recall

worst_classes = class_analysis.sort_values("Recall").head(10)

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    worst_classes["ClassId"].astype(str),
    worst_classes["Recall"] * 100,
    color="#247b75"
)

ax.invert_yaxis()
ax.set_xlabel("Recall (%)")
ax.set_ylabel("Traffic Sign Class ID")
ax.set_title("10 Classes with the Lowest Recall")
ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=3)
ax.set_xlim(0, 100)

plt.tight_layout()
plt.savefig("results_comparison/lowest_recall.png", dpi=300)
plt.close()

# 8. Ten most frequent misclassifications

errors = pd.read_csv("results_comparison/common_errors.csv")

top_errors = errors.sort_values(
    "Count", ascending=False
).head(10).copy()

speed_limits = {
    0: "20", 1: "30", 2: "50", 3: "60",
    4: "70", 5: "80", 7: "100", 8: "120"
}

top_errors["Actual"] = top_errors["y_true"].map(speed_limits)
top_errors["Predicted"] = top_errors["y_pred"].map(speed_limits)

top_errors["Pair"] = (
    top_errors["Actual"] + " → " + top_errors["Predicted"]
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    top_errors["Pair"],
    top_errors["Count"],
    color="#247b75"
)

ax.invert_yaxis()
ax.set_xlabel("Number of Incorrect Predictions")
ax.set_ylabel("Actual → Predicted (km/h)")
ax.set_title("10 Most Frequent Misclassifications")
ax.bar_label(ax.containers[0], padding=3)
ax.set_xlim(0, top_errors["Count"].max() * 1.15)

plt.tight_layout()
plt.savefig("results_comparison/top_10_errors.png", dpi=300)
plt.close()
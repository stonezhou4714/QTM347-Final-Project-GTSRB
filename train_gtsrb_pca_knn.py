"""GTSRB traffic sign classification using PCA and K-nearest neighbors.

Run from the repository: python train_gtsrb_pca_knn.py
Requires the shared data/gtsrb_32.npz and gtsrb_data.py.
Tune on validation macro F1; evaluate the selected model on held-out test data.
"""
import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

from gtsrb_data import load_gtsrb, DEFAULT_PATH

SEED = 42
CLASSES = np.arange(43)


def scores(y, pred):
    return dict(accuracy=accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=CLASSES, average='macro', zero_division=0),
                macro_precision=precision_score(y, pred, labels=CLASSES, average='macro', zero_division=0),
                macro_recall=recall_score(y, pred, labels=CLASSES, average='macro', zero_division=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).resolve().parent / 'pca_knn_run')
    parser.add_argument('--components', type=int, nargs='+', default=[50, 100, 150])
    parser.add_argument('--neighbors', type=int, nargs='+', default=[1, 3, 5, 7, 9])
    parser.add_argument('--save-model', action='store_true', help='Save large model locally; do not commit it.')
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    print('Loading shared data...', flush=True)
    X_train, y_train, X_val, y_val, X_test, y_test = load_gtsrb(path=args.data, flatten=True)
    print('Train / validation / test:', X_train.shape, X_val.shape, X_test.shape, flush=True)
    dims = sorted(set(args.components))
    ks = sorted(set(args.neighbors))
    if min(dims) < 1 or max(dims) > min(X_train.shape) or min(ks) < 1 or max(ks) > len(X_train):
        parser.error('Invalid component or neighbor count.')

    # Fit PCA only on training data. Reuse nested components for each candidate.
    start = perf_counter()
    pca = PCA(n_components=max(dims), svd_solver='randomized', random_state=SEED)
    Z_train = pca.fit_transform(X_train)
    pca_fit_seconds = perf_counter() - start
    Z_val = pca.transform(X_val)
    variance = np.cumsum(pca.explained_variance_ratio_)
    del X_train, X_val
    plt.figure(figsize=(7, 4))
    plt.plot(np.arange(1, len(variance)+1), variance * 100)
    plt.xlabel('Number of principal components'); plt.ylabel('Cumulative explained variance (%)')
    plt.title('PCA explained variance'); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(out / 'explained_variance.png', dpi=160); plt.close()
    pd.DataFrame({'components': np.arange(1, len(variance)+1), 'cumulative_variance': variance}).to_csv(out / 'explained_variance.csv', index=False)

    # One nearest-neighbor search per PCA dimension; reuse distances' ordering
    # for each k. Uniform voting breaks class-count ties by smallest label.
    rows = []
    for d in dims:
        train = np.ascontiguousarray(Z_train[:, :d])
        val = np.ascontiguousarray(Z_val[:, :d])
        knn = KNeighborsClassifier(n_neighbors=max(ks), algorithm='brute', metric='euclidean', n_jobs=-1)
        knn.fit(train, y_train)
        indices = knn.kneighbors(val, return_distance=False)
        labels = y_train[indices]
        for k in ks:
            votes = np.zeros((len(val), len(CLASSES)), dtype=np.int32)
            np.add.at(votes, (np.repeat(np.arange(len(val)), k), labels[:, :k].ravel()), 1)
            pred = votes.argmax(axis=1)
            row = {'components': d, 'neighbors': k, 'explained_variance': float(variance[d-1]), **scores(y_val, pred)}
            rows.append(row)
            print(f"PCA={d:3d} K={k:2d} | val accuracy={row['accuracy']:.4f} macro F1={row['macro_f1']:.4f}", flush=True)
    tuning = pd.DataFrame(rows).sort_values(['macro_f1', 'accuracy', 'components', 'neighbors'], ascending=[False, False, True, True])
    tuning.to_csv(out / 'validation_results.csv', index=False)
    best = tuning.iloc[0]
    d, k = int(best.components), int(best.neighbors)
    print(f'Selected PCA={d}, K={k}', flush=True)
    plt.figure(figsize=(7, 4))
    for n in ks:
        subset = tuning[tuning.neighbors == n].sort_values('components')
        plt.plot(subset.components, subset.macro_f1, marker='o', label=f'K={n}')
    plt.xlabel('PCA components'); plt.ylabel('Validation macro F1'); plt.legend(); plt.tight_layout()
    plt.savefig(out / 'validation_tuning.png', dpi=160); plt.close()

    # Keep the original training split, as in the CNN workflow.
    start = perf_counter()
    model = KNeighborsClassifier(n_neighbors=k, algorithm='brute', metric='euclidean', n_jobs=-1)
    model.fit(np.ascontiguousarray(Z_train[:, :d]), y_train)
    knn_fit_seconds = perf_counter() - start
    start = perf_counter()
    Z_test = np.ascontiguousarray(pca.transform(X_test)[:, :d])
    pred = model.predict(Z_test)
    prediction_seconds = perf_counter() - start
    metrics = {'model': 'PCA + KNN', 'components': d, 'neighbors': k,
               'validation_macro_f1': float(best.macro_f1), **scores(y_test, pred),
               'pca_fit_seconds': pca_fit_seconds, 'knn_fit_seconds': knn_fit_seconds,
               'prediction_seconds': prediction_seconds, 'test_samples': len(y_test)}
    pd.DataFrame([metrics]).to_csv(out / 'model_metrics.csv', index=False)
    pd.DataFrame({'test_index': np.arange(len(y_test)), 'y_true': y_test, 'y_pred': pred}).to_csv(out / 'test_predictions.csv', index=False)
    pd.DataFrame(classification_report(y_test, pred, labels=CLASSES, output_dict=True, zero_division=0)).T.to_csv(out / 'classification_report.csv')
    cm = confusion_matrix(y_test, pred, labels=CLASSES)
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(out / 'confusion_matrix.csv')
    fig, ax = plt.subplots(figsize=(12, 11))
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=CLASSES, normalize='true'), display_labels=CLASSES).plot(ax=ax, include_values=False, cmap='Blues', xticks_rotation='vertical')
    ax.set_title('PCA + KNN: row-normalized test confusion matrix'); fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.png', dpi=160); plt.close(fig)
    wrong = np.flatnonzero(pred != y_test)[:12]
    if len(wrong):
        fig, axes = plt.subplots(3, 4, figsize=(10, 8))
        for ax in axes.flat: ax.axis('off')
        for ax, i in zip(axes.flat, wrong):
            ax.imshow(X_test[i].reshape(32, 32, 3)); ax.set_title(f'True: {y_test[i]} / Pred: {pred[i]}')
        fig.tight_layout(); fig.savefig(out / 'misclassified.png', dpi=160); plt.close(fig)
    if args.save_model:
        import joblib
        joblib.dump({'pca': pca, 'components': d, 'knn': model}, out / 'pca_knn.joblib')
    print(pd.Series(metrics).to_string(), flush=True)
    print(f'Results saved to {out}', flush=True)


if __name__ == '__main__':
    main()

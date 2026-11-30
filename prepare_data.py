"""Load, split, and preprocess a labeled numeric dataset."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rbf import GaussianRBFClassifier


def load_csv(path, label_column):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns):
            raise ValueError("CSV column names must be unique.")
        if label_column not in columns:
            raise ValueError(f"Label column {label_column!r} is missing.")
        features = [name for name in columns if name != label_column]
        if not features:
            raise ValueError("At least one feature column is required.")

        rows, labels = [], []
        for row in reader:
            label = (row[label_column] or "").strip()
            if not label:
                raise ValueError(f"Missing class label on CSV line {reader.line_num}.")
            try:
                values = [float(row[name]) for name in features]
            except (ValueError, TypeError) as error:
                raise ValueError(
                    f"Expected numeric features on CSV line {reader.line_num}."
                ) from error
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite feature on CSV line {reader.line_num}.")
            rows.append(values)
            labels.append(label)

    if not rows:
        raise ValueError("The CSV contains no data rows.")
    return np.asarray(rows), np.asarray(labels), features


def stratified_split(labels, test_fraction, seed):
    """Approximate the test fraction per class while keeping all classes in training."""
    if not 0 < test_fraction < 1:
        raise ValueError("The test fraction must be between 0 and 1.")
    classes, group_ids = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two classes.")

    rng = np.random.default_rng(seed)
    train, test = [], []
    for group in range(len(classes)):
        indices = rng.permutation(np.flatnonzero(group_ids == group))
        test_count = min(len(indices) - 1, max(1, round(len(indices) * test_fraction)))
        train.extend(indices[test_count:])
        test.extend(indices[:test_count])
    if not test:
        raise ValueError("The test set is empty. At least one class needs two rows.")
    return rng.permutation(train), rng.permutation(test)


class Preprocessor:
    """Apply training-derived IQR bounds, then optionally project onto PCA axes."""

    def __init__(self, cap_outliers=True, components=None):
        self.cap_outliers = cap_outliers
        self.components = components

    def fit(self, features):
        q1, q3 = np.quantile(features, [0.25, 0.75], axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - 1.5 * iqr
        self.upper_ = q3 + 1.5 * iqr
        self.axes_ = None
        if self.components is not None:
            maximum = min(len(features) - 1, features.shape[1])
            if not 1 <= self.components <= maximum:
                raise ValueError(f"PCA components must be between 1 and {maximum}.")
            processed = self._cap(features)
            self.mean_ = processed.mean(axis=0)
            _, _, axes = np.linalg.svd(processed - self.mean_, full_matrices=False)
            self.axes_ = axes[:self.components]
        return self

    def outlier_mask(self, features):
        return (features < self.lower_) | (features > self.upper_)

    def _cap(self, features):
        if self.cap_outliers:
            return np.clip(features, self.lower_, self.upper_)
        return features

    def transform(self, features):
        processed = self._cap(features)
        if self.axes_ is not None:
            return (processed - self.mean_) @ self.axes_.T
        return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--demo", action="store_true")
    parser.add_argument("--label", default="label")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--components", type=int)
    parser.add_argument("--no-cap", action="store_true")
    parser.add_argument("--rbf-centers", type=int, help="Train and evaluate a plain RBF classifier.")
    parser.add_argument("--tlbo-iterations", type=int, help="Also train and evaluate a TLBO-optimized RBF.")
    parser.add_argument("--tlbo-population", type=int, default=10)
    args = parser.parse_args()
    if args.tlbo_iterations is not None and args.rbf_centers is None:
        parser.error("--tlbo-iterations requires --rbf-centers.")

    try:
        if args.demo:
            rng = np.random.default_rng(0)
            labels = np.repeat(["A", "B"], 50)
            features = rng.normal(size=(100, 4)) + (labels == "B")[:, None]
            features[::17, 0] += 20
            names = [f"feature_{i + 1}" for i in range(features.shape[1])]
        else:
            features, labels, names = load_csv(args.csv, args.label)

        train, test = stratified_split(labels, args.test_fraction, args.seed)
        processor = Preprocessor(not args.no_cap, args.components).fit(features[train])
        summary = {"capping_enabled": processor.cap_outliers, "pca_components": args.components}
        processed = {}
        for split, indices in (("train", train), ("test", test)):
            values = features[indices]
            processed[split] = processor.transform(values)
            mask = processor.outlier_mask(values)
            classes, counts = np.unique(labels[indices], return_counts=True)
            class_counts = {label: int(count) for label, count in zip(classes, counts)}
            summary[split] = {
                "rows": len(indices),
                "classes": class_counts,
                "features_before": len(names),
                "features_after": processed[split].shape[1],
                "rows_with_outliers": int(mask.any(axis=1).sum()),
                "flagged_values_by_feature": dict(zip(names, mask.sum(axis=0).tolist())),
                "capped_values": int(mask.sum()) if processor.cap_outliers else 0,
            }
        if args.rbf_centers is not None:
            model = GaussianRBFClassifier(args.rbf_centers, args.seed)
            model.fit(processed["train"], labels[train])
            summary["rbf"] = evaluate_rbf(model, processed["test"], labels[test])
            if args.tlbo_iterations is not None:
                model.fit(
                    processed["train"], labels[train],
                    tlbo_iterations=args.tlbo_iterations,
                    tlbo_population=args.tlbo_population,
                )
                summary["rbf_tlbo"] = evaluate_rbf(model, processed["test"], labels[test])
                summary["rbf_tlbo"]["best_training_mse"] = model.tlbo_loss_history_
        print(json.dumps(summary, indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


def evaluate_rbf(model, features, labels):
    predictions = model.predict(features)
    return {
        "centers": len(model.centers_),
        "test_accuracy": float(np.mean(predictions == labels)),
        "test_predictions": predictions.tolist(),
    }


if __name__ == "__main__":
    main()

"""Compare the paper's classifiers under four preprocessing configurations."""

import argparse
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from benchmark_data import PCA_COMPONENTS, SOURCES, fetch_files, load_dataset
from prepare_data import Preprocessor, stratified_split
from rbf import GaussianRBFClassifier


def impute(train, test):
    """Estimate missing-value replacements from the training split."""
    if not (np.isnan(train).any() or np.isnan(test).any()):
        return train, test
    medians = np.zeros(train.shape[1])
    observed = ~np.isnan(train).all(axis=0)
    medians[observed] = np.nanmedian(train[:, observed], axis=0)
    return np.where(np.isnan(train), medians, train), np.where(np.isnan(test), medians, test)


def fit_models(train, labels, args, *, include_plain=True, progress=None):
    rbf = GaussianRBFClassifier(args.centers, args.seed)
    if include_plain:
        yield "rbf", rbf.fit(train, labels)
    yield "rbf_tlbo", GaussianRBFClassifier(args.centers, args.seed).fit(
        train, labels, tlbo_iterations=args.iterations, tlbo_population=args.population, progress=progress
    )
    yield "logistic", make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, random_state=args.seed)
    ).fit(train, labels)
    yield "decision_tree", DecisionTreeClassifier(random_state=args.seed).fit(train, labels)


def diabetes_roc(features, labels, args):
    splitter = StratifiedKFold(n_splits=10, shuffle=True, random_state=args.seed)
    positive = "tested_positive"
    scores = {}
    for train, test in splitter.split(features, labels):
        processor = Preprocessor().fit(features[train])
        training = processor.transform(features[train])
        testing = processor.transform(features[test])
        for name, model in fit_models(training, labels[train], args, include_plain=False):
            positive_index = list(model.classes_).index(positive)
            if name == "rbf_tlbo":
                values = model.decision_function(testing)
                fold_scores = values[:, positive_index] - values[:, 1 - positive_index]
            else:
                fold_scores = model.predict_proba(testing)[:, positive_index]
            scores.setdefault(name, np.zeros(len(labels)))[test] = fold_scores
    actual = labels == positive
    results = {}
    for name, predictions in scores.items():
        fpr, tpr, _ = roc_curve(actual, predictions)
        results[name] = {"auc": roc_auc_score(actual, predictions),
                         "false_positive_rate": fpr.tolist(), "true_positive_rate": tpr.tolist()}
    return results


def benchmark_dataset(dataset, args):
    files = fetch_files(dataset, args.data_dir, args.download)
    features, labels, official_train = load_dataset(dataset, files)
    if official_train is None:
        train, test = stratified_split(labels, 0.2, args.seed)
    else:
        train = np.arange(official_train)
        test = np.arange(official_train, len(labels))
    available_train = len(train)
    if dataset == "forest" and 0 < args.forest_train_limit < len(train):
        train, _ = train_test_split(
            train, train_size=args.forest_train_limit, stratify=labels[train], random_state=args.seed
        )
    train_values, test_values = impute(features[train], features[test])
    classes = np.unique(labels)
    results = []
    for cap in (False, True):
        for components in (None, PCA_COMPONENTS[dataset]):
            processor = Preprocessor(cap, components).fit(train_values)
            training = processor.transform(train_values)
            testing = processor.transform(test_values)
            models = {}
            for name, model in fit_models(training, labels[train], args):
                predictions = model.predict(testing)
                models[name] = {
                    "accuracy": float(np.mean(predictions == labels[test])),
                    "confusion_matrix": confusion_matrix(labels[test], predictions, labels=classes).tolist(),
                }
                if name == "rbf_tlbo":
                    models[name]["best_training_mse"] = model.tlbo_loss_history_
            results.append({
                "capping": cap,
                "pca_components": components,
                "features_after": training.shape[1],
                "flagged_train_values": int(processor.outlier_mask(train_values).sum()),
                "flagged_test_values": int(processor.outlier_mask(test_values).sum()),
                "models": models,
            })
    report = {
        "source_rows": len(labels), "source_features": features.shape[1],
        "available_train_rows": available_train, "train_rows": len(train), "test_rows": len(test),
        "split": "official" if official_train is not None else "stratified",
        "classes": classes.tolist(), "configurations": results,
    }
    if dataset == "diabetes":
        report["roc_10_fold_capping_without_pca"] = diabetes_roc(features, labels, args)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--data-dir", type=Path, default=Path("benchmark-data"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--centers", type=int, default=12)
    parser.add_argument("--population", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--forest-train-limit", type=int, default=12000,
                        help="Maximum forest training rows, or 0 to use the entire training split.")
    args = parser.parse_args()
    if args.centers < 1 or args.population < 2 or args.iterations < 1 or args.forest_train_limit < 0:
        parser.error("Use positive centers and iterations, at least two learners, and a nonnegative forest limit.")
    report = {
        "settings": {"seed": args.seed, "centers": args.centers, "population": args.population,
                     "iterations": args.iterations, "forest_train_limit": args.forest_train_limit,
                     "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "datasets": {},
    }
    try:
        with threadpool_limits(limits=1):
            for dataset in args.datasets:
                print(f"Running {dataset}...", flush=True)
                report["datasets"][dataset] = benchmark_dataset(dataset, args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
        print(f"Saved {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

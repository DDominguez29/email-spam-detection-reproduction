"""Tune KNN, Decision Tree, and Random Forest separately for spam detection."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .run_spam_models import HANDOFF, RESULTS, SEED, SPAM, evaluate, make_preprocessor, model_specs


def model_grids():
    # Class weights affect tree fitting. Neighbor weights affect KNN voting.
    class_weights = [None, "balanced", {0: 1, SPAM: 0.75}, {0: 1, SPAM: 1.5}]
    return {
        "knn": {
            "model__metric": ["cosine", "euclidean"],
            "model__n_neighbors": [1, 3, 5, 7, 9],
            "model__weights": ["uniform", "distance"],
            "text__counts__binary": [True, False],
        },
        "decision_tree": {
            "model__criterion": ["gini", "entropy"],
            "model__max_depth": [9, 20, None],
            "model__class_weight": class_weights,
            "text__counts__min_df": [1, 2],
        },
        "random_forest": {
            "model__n_estimators": [100, 250],
            "model__max_depth": [None],
            "model__max_features": ["sqrt", 0.03],
            "model__class_weight": class_weights,
            "text__counts__min_df": [2],
        },
    }


def select_threshold(estimator, train, folds, jobs):
    scores = cross_val_predict(
        estimator, train.text, train.spam, cv=folds, method="predict_proba", n_jobs=jobs
    )[:, SPAM]
    thresholds = np.arange(5, 100, 5) / 100
    accuracy = ((scores[:, None] > thresholds) == train.spam.to_numpy()[:, None]).mean(axis=0)
    best = max(range(len(thresholds)), key=lambda i: (accuracy[i], -abs(thresholds[i] - 0.5)))
    return float(thresholds[best]), float(accuracy[best])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CV workers")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=RESULTS / "baseline" / "model_comparison.csv",
        help="Baseline comparison CSV from run_spam_models",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "optimized")
    args = parser.parse_args()

    split_dir = HANDOFF / "data" / "processed"
    columns = ["text", "spam"]
    train = pd.read_csv(split_dir / "train.csv", usecols=columns, keep_default_na=False)
    test = pd.read_csv(split_dir / "test.csv", usecols=columns, keep_default_na=False)
    baseline = pd.read_csv(args.baseline).set_index("model")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    grids = model_grids()
    rows = []

    with TemporaryDirectory(prefix="spam-model-cv-") as cache:
        for name, classifier, paper_grid, _ in model_specs():
            print(f"Tuning {name}...", flush=True)
            pipeline = Pipeline([
                ("text", make_preprocessor()),
                ("scale", "passthrough"),
                ("model", classifier),
            ], memory=cache)
            expanded = grids[name]
            if name == "knn":
                expanded = {**expanded, "scale": [TfidfTransformer(sublinear_tf=True)]}
            search = GridSearchCV(
                pipeline,
                [{f"model__{key}": values for key, values in paper_grid.items()}, expanded],
                cv=folds, scoring="accuracy", n_jobs=args.jobs, error_score="raise",
            )
            search.fit(train.text, train.spam)
            fitted = search.best_estimator_
            threshold, tuning_accuracy = select_threshold(fitted, train, folds, args.jobs)
            metrics = evaluate(fitted, test.text, test.spam, threshold=threshold)
            original = baseline.loc[name, "accuracy"]
            rows.append({
                "model": name,
                "best_params": json.dumps(search.best_params_, default=str),
                "threshold": threshold,
                "cv_accuracy_default_threshold": search.best_score_,
                "threshold_tuning_accuracy": tuning_accuracy,
                "baseline_accuracy": original,
                "test_accuracy_default_threshold": evaluate(fitted, test.text, test.spam)["accuracy"],
                **metrics,
                "accuracy_gain_pp": 100 * (metrics["accuracy"] - original),
            })
            print(f"{name}: threshold {threshold:.2f}, test accuracy {metrics['accuracy']:.4f}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "optimized_model_comparison.csv", index=False)


if __name__ == "__main__":
    main()

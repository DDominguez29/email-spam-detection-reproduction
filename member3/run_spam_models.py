"""Tune and evaluate KNN, Decision Tree, and Random Forest on the shared split."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from member1_handoff.preprocessing import make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "member1_handoff"
RESULTS = ROOT / "results" / "member3"
SEED = 42
SPAM = 1


def model_specs():
    """Return each classifier, its Table 1 grid, and its Table 2 scores."""
    return [
        (
            "knn",
            KNeighborsClassifier(),
            {"n_neighbors": list(range(5, 11))},
            (0.90, 0.91, 0.63, 0.74, 0.95),
        ),
        (
            "decision_tree",
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": list(range(1, 10)), "criterion": ["gini", "entropy"]},
            (0.94, 0.82, 0.96, 0.88, 0.95),
        ),
        (
            "random_forest",
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": [10, 20, 30], "max_depth": [2, 5, 7, 10]},
            (0.84, 1.00, 0.28, 0.42, 0.99),
        ),
    ]


def evaluate(estimator, text, labels, *, threshold=None):
    spam_column = list(estimator.classes_).index(SPAM)
    spam_scores = estimator.predict_proba(text)[:, spam_column]
    predictions = estimator.predict(text) if threshold is None else (spam_scores > threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label=SPAM, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, SPAM]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc_score(labels, spam_scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CV workers")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "baseline")
    args = parser.parse_args()

    split_dir = HANDOFF / "data" / "processed"
    train = pd.read_csv(split_dir / "train.csv", usecols=["text", "spam"], keep_default_na=False)
    test = pd.read_csv(split_dir / "test.csv", usecols=["text", "spam"], keep_default_na=False)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    comparisons = []
    tuning_history = []
    for name, classifier, grid, paper_scores in model_specs():
        print(f"Tuning {name}...", flush=True)
        pipeline = Pipeline([("text", make_preprocessor()), ("model", classifier)])
        search = GridSearchCV(
            pipeline,
            {f"model__{parameter}": values for parameter, values in grid.items()},
            cv=folds,
            scoring="accuracy",
            n_jobs=args.jobs,
            error_score="raise",
        )
        search.fit(train["text"], train["spam"])
        best_params = {
            key.removeprefix("model__"): value for key, value in search.best_params_.items()
        }
        metrics = evaluate(search.best_estimator_, test["text"], test["spam"])
        comparison = {
            "model": name,
            "best_params": best_params,
            "cv_accuracy": search.best_score_,
            **metrics,
        }
        for metric, paper_score in zip(
            ("accuracy", "precision", "recall", "f1", "roc_auc"), paper_scores, strict=True
        ):
            comparison[f"paper_{metric}"] = paper_score
            comparison[f"delta_{metric}"] = metrics[metric] - paper_score
        comparisons.append(comparison)

        history = pd.DataFrame(search.cv_results_)
        history.insert(0, "model", name)
        tuning_history.append(history)

    results = pd.DataFrame(comparisons)
    results.to_csv(args.output_dir / "model_comparison.csv", index=False)
    pd.concat(tuning_history, ignore_index=True).to_csv(
        args.output_dir / "tuning_history.csv", index=False
    )
    columns = ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "fp", "fn"]
    print(results[columns].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

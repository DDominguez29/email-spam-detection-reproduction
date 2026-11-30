"""Train the Member 2 spam classifiers on Member 1's fixed split."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from member1_handoff.preprocessing import make_preprocessor

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "member1_handoff"
SEED = 42
FOLDS = 5
METRICS = ("accuracy", "spam_precision", "spam_recall", "spam_f1", "roc_auc")
PAPER_RESULTS = {  # Kontsewaya et al. (2021), Table 2, p. 485
    "naive_bayes": (0.99, 0.97, 0.99, 0.98, 1.00),
    "logistic_regression": (0.99, 0.98, 0.96, 0.97, 0.95),
    "svm": (0.98, 0.98, 0.95, 0.96, 1.00),
}


def read_split(name):
    csv_path = HANDOFF / "data" / "processed" / f"{name}.csv"
    split = pd.read_csv(csv_path, keep_default_na=False)
    artifacts = HANDOFF / "artifacts"
    ids = np.load(artifacts / f"{name}_row_ids.npy")
    labels = np.load(artifacts / f"y_{name}.npy")
    if not (
        np.array_equal(split["source_row_id"], ids)
        and np.array_equal(split["spam"], labels)
        and set(labels) == {0, 1}
        and split["source_row_id"].is_unique
        and split["clean_text"].is_unique
    ):
        raise ValueError(f"{name}.csv does not match the shared split contract")
    with csv_path.open("rb") as handle:
        return split, hashlib.file_digest(handle, "sha256").hexdigest()


def model_specs():
    logistic_grid = {
        "classifier__C": np.logspace(-3, 3, 7).tolist(),
        "classifier__l1_ratio": [1.0, 0.0],  # L1 and L2 in scikit-learn 1.9
    }
    svm_grid = [
        {"classifier__kernel": ["linear"], "classifier__C": [1, 10, 100, 1000]},
        {
            "classifier__kernel": ["rbf"],
            "classifier__C": [1, 10, 100, 1000],
            "classifier__gamma": [1, 0.1, 0.001, 0.0001],
        },
    ]
    return [
        ("naive_bayes", MultinomialNB(alpha=1.0), None, "counts"),
        (
            "logistic_regression",
            LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED),
            logistic_grid,
            "counts",
        ),
        ("svm", SVC(cache_size=256), svm_grid, "counts"),
        (
            "logistic_regression_tfidf",
            LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED),
            logistic_grid,
            "tfidf",
        ),
    ]


def fit_models(train, jobs, cache_dir):
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    X = train["text"]
    y = train["spam"]
    fitted = {}
    selections = {}
    for name, classifier, grid, representation in model_specs():
        print(f"Training {name}", flush=True)
        steps = list(make_preprocessor().steps)
        if representation == "tfidf":
            steps.append(("tfidf", TfidfTransformer()))
        pipeline = Pipeline(steps + [("classifier", classifier)], memory=cache_dir)
        if grid is None:
            scores = cross_val_score(
                pipeline, X, y, cv=folds, scoring="f1", n_jobs=jobs, error_score="raise"
            )
            fitted[name] = pipeline.fit(X, y)
            candidates = [{"parameters": {"classifier__alpha": 1.0}, "fold_f1": scores.tolist()}]
            selected = 0
        else:
            search = GridSearchCV(
                pipeline, grid, cv=folds, scoring="f1", n_jobs=jobs, error_score="raise"
            ).fit(X, y)
            fitted[name] = search.best_estimator_
            results = search.cv_results_
            candidates = [
                {
                    "parameters": params,
                    "fold_f1": [float(results[f"split{i}_test_score"][j]) for i in range(FOLDS)],
                }
                for j, params in enumerate(results["params"])
            ]
            selected = int(search.best_index_)
        fitted[name].memory = None
        best = candidates[selected]
        selections[name] = {
            "representation": representation,
            "selected_parameters": best["parameters"],
            "mean_cv_spam_f1": float(np.mean(best["fold_f1"])),
            "candidates": candidates,
        }
        print(f"  CV spam F1 {selections[name]['mean_cv_spam_f1']:.4f} {best['parameters']}", flush=True)
    return fitted, selections


def evaluate(models, test, output):
    rows = []
    predictions = test[["source_row_id", "spam"]].copy()
    X = test["text"]
    y = test["spam"]
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    for name, model in models.items():
        labels = model.predict(X)
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X)
        else:
            log_proba = model.predict_log_proba(X)
            scores = log_proba[:, 1] - log_proba[:, 0]
        precision, recall, f1, _ = precision_recall_fscore_support(
            y, labels, average="binary", pos_label=1, zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
        if name in PAPER_RESULTS:
            rows.append({"model": name, "source": "paper", **dict(zip(METRICS, PAPER_RESULTS[name]))})
        rows.append(
            {
                "model": name,
                "source": "extension" if name.endswith("_tfidf") else "reproduction",
                "accuracy": accuracy_score(y, labels),
                "spam_precision": precision,
                "spam_recall": recall,
                "spam_f1": f1,
                "roc_auc": roc_auc_score(y, scores),
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
            }
        )
        predictions[f"{name}_label"] = labels
        predictions[f"{name}_score"] = scores
        joblib.dump(model, model_dir / f"{name}.joblib", compress=3)
    comparison = pd.DataFrame(rows)
    for column in ("true_negatives", "false_positives", "false_negatives", "true_positives"):
        comparison[column] = comparison[column].astype("Int64")
    comparison.to_csv(output / "comparison.csv", index=False, float_format="%.8f")
    predictions.to_csv(output / "predictions.csv", index=False)
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_experiment(output, jobs, cache_dir):
    train, train_hash = read_split("train")
    with (
        joblib.parallel_config(backend="threading"),
        threadpool_limits(limits=1),
    ):
        models, selections = fit_models(train, jobs, cache_dir)
    test, test_hash = read_split("test")
    if (
        set(train["source_row_id"]).intersection(test["source_row_id"])
        or set(train["clean_text"]).intersection(test["clean_text"])
    ):
        raise ValueError("Shared train and test splits overlap")
    evaluate(models, test, output)
    metadata = {
        "cv": {"folds": FOLDS, "stratified": True, "shuffle": True, "seed": SEED, "scoring": "spam_f1"},
        "shared_split": {
            "train_rows": len(train),
            "test_rows": len(test),
            "train_sha256": train_hash,
            "test_sha256": test_hash,
            "stopwords_sha256": hashlib.sha256(
                (HANDOFF / "resources" / "english_stopwords.txt").read_bytes()
            ).hexdigest(),
        },
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        },
        "models": selections,
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "member2")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel CV fits")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.output.exists():
        parser.error(f"Output already exists. Choose a new --output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".member2-", dir=args.output.parent) as temporary:
        root = Path(temporary)
        staged_output = root / "run"
        staged_output.mkdir()
        run_experiment(staged_output, args.jobs, str(root / "cache"))
        staged_output.rename(args.output)


if __name__ == "__main__":
    main()

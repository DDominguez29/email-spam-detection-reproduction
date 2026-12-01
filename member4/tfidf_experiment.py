"""Run Member 4's TF-IDF extension on Member 1's fixed email split.

Run from the project root:
    python -m member4.tfidf_experiment

This script reads, but never modifies, files owned by Members 1-3. All output
is written to results/member4 (or the directory supplied with --output).
"""

import argparse
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from member1_handoff.preprocessing import make_preprocessor

MEMBER4_ROOT = Path(__file__).resolve().parents[1]
MEMBER4_HANDOFF = MEMBER4_ROOT / "member1_handoff"
MEMBER4_SEED = 42
MEMBER4_FOLDS = 5
MEMBER4_C_VALUES = np.logspace(-3, 3, 7).tolist()


def member4_sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def member4_read_shared_split(split_name):
    """Read Member 1's CSV and validate IDs/labels against its saved artifacts."""
    csv_path = MEMBER4_HANDOFF / "data" / "processed" / f"{split_name}.csv"
    artifact_dir = MEMBER4_HANDOFF / "artifacts"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Extract 1_process.zip into the project root."
        )

    frame = pd.read_csv(csv_path, keep_default_na=False)
    required = {"source_row_id", "text", "spam", "clean_text"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{split_name}.csv must contain {sorted(required)}; found {list(frame.columns)}"
        )

    ids_path = artifact_dir / f"{split_name}_row_ids.npy"
    labels_path = artifact_dir / f"y_{split_name}.npy"
    if not ids_path.exists() or not labels_path.exists():
        raise FileNotFoundError("Member 1 row-ID or label artifacts are missing.")

    saved_ids = np.load(ids_path)
    saved_labels = np.load(labels_path)
    csv_ids = frame["source_row_id"].to_numpy(dtype=np.int64)
    csv_labels = frame["spam"].to_numpy(dtype=np.int64)
    if not np.array_equal(csv_ids, saved_ids):
        raise ValueError(f"{split_name}.csv row IDs do not match Member 1 artifacts.")
    if not np.array_equal(csv_labels, saved_labels):
        raise ValueError(f"{split_name}.csv labels do not match Member 1 artifacts.")
    if set(np.unique(csv_labels)) != {0, 1}:
        raise ValueError("Expected binary labels: ham=0 and spam=1.")
    if not frame["source_row_id"].is_unique or not frame["clean_text"].is_unique:
        raise ValueError(f"{split_name}.csv contains duplicate row IDs or clean_text.")
    return frame, member4_sha256_file(csv_path)


def member4_make_tfidf_pipeline(classifier):
    """Use Member 1's cleaner/count vectorizer, then Member 2-style TF-IDF."""
    steps = list(make_preprocessor().steps)
    steps.append(("member4_tfidf_transformer", TfidfTransformer()))
    steps.append(("member4_classifier", classifier))
    return Pipeline(steps)


def member4_fit_tfidf_models(train_frame, jobs):
    """Fit TF-IDF NB and refit Member 2's already-tuned TF-IDF Logistic Regression."""
    cv = StratifiedKFold(
        n_splits=MEMBER4_FOLDS, shuffle=True, random_state=MEMBER4_SEED
    )
    train_text = train_frame["text"]
    train_labels = train_frame["spam"].to_numpy(dtype=np.int64)
    models = {}
    selections = {}

    # MultinomialNB uses alpha=1.0 to match Member 2's CountVectorizer baseline.
    nb_pipeline = member4_make_tfidf_pipeline(MultinomialNB(alpha=1.0))
    nb_scores = cross_val_score(
        nb_pipeline, train_text, train_labels, cv=cv, scoring="f1",
        n_jobs=jobs, error_score="raise"
    )
    models["naive_bayes_tfidf"] = nb_pipeline.fit(train_text, train_labels)
    selections["naive_bayes_tfidf"] = {
        "representation": "CountVectorizer features transformed with TF-IDF",
        "selected_parameters": {"member4_classifier__alpha": 1.0},
        "mean_cv_spam_f1": float(np.mean(nb_scores)),
        "fold_spam_f1": [float(value) for value in nb_scores],
        "parameter_selection": "Fixed alpha=1.0, matching Member 2's Naive Bayes setup",
    }

    # Member 2 already performed the documented five-fold search for this
    # TF-IDF Logistic Regression model. Reuse its selected parameters instead
    # of repeating the expensive 70-fit grid search or changing the selection.
    member2_run_path = MEMBER4_ROOT / "results" / "member2" / "run.json"
    if not member2_run_path.exists():
        raise FileNotFoundError(
            f"Missing {member2_run_path}; Member 2's run.json is required to "
            "reuse the selected TF-IDF Logistic Regression parameters."
        )
    member2_run = json.loads(member2_run_path.read_text(encoding="utf-8"))
    member2_lr_details = member2_run.get("models", {}).get("logistic_regression_tfidf")
    if not member2_lr_details:
        raise ValueError("Member 2 run.json has no logistic_regression_tfidf entry.")
    member2_lr_parameters = member2_lr_details.get("selected_parameters", {})
    member4_selected_c = float(member2_lr_parameters.get("classifier__C", 1.0))
    member4_selected_l1_ratio = float(member2_lr_parameters.get("classifier__l1_ratio", 0.0))

    lr_classifier = LogisticRegression(
        solver="liblinear",
        max_iter=5000,
        random_state=MEMBER4_SEED,
        C=member4_selected_c,
        l1_ratio=member4_selected_l1_ratio,
    )
    lr_pipeline = member4_make_tfidf_pipeline(lr_classifier)
    models["logistic_regression_tfidf"] = lr_pipeline.fit(train_text, train_labels)
    selections["logistic_regression_tfidf"] = {
        "representation": "CountVectorizer features transformed with TF-IDF",
        "selected_parameters": member2_lr_parameters,
        "mean_cv_spam_f1": member2_lr_details.get("mean_cv_spam_f1"),
        "parameter_selection": "Reused Member 2's completed five-fold GridSearchCV result; refitted on the shared training split",
        "source_run": "results/member2/run.json",
    }
    return models, selections

def member4_calculate_metrics(y_true, y_pred, y_score):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "spam_precision": float(precision),
        "spam_recall": float(recall),
        "spam_f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def member4_save_confusion_matrix(y_true, y_pred, model_name, output_dir):
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Ham (0)", "Spam (1)"],
        yticklabels=["Ham (0)", "Spam (1)"],
        xlabel="Predicted label", ylabel="Actual label",
        title=f"Confusion matrix: {model_name.replace('_', ' ').title()}",
    )
    threshold = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            ax.text(
                column, row, f"{matrix[row, column]:,}",
                ha="center", va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=12,
            )
    fig.colorbar(image, ax=ax, label="Number of emails")
    fig.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=180)
    plt.close(fig)


def member4_load_count_baselines():
    """Read, but do not change, Member 2's CountVectorizer baseline metrics."""
    path = MEMBER4_ROOT / "results" / "member2" / "comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Member 2 comparison file: {path}")
    baseline = pd.read_csv(path)
    baseline = baseline[
        (baseline["source"] == "reproduction")
        & baseline["model"].isin(["naive_bayes", "logistic_regression"])
    ].copy()
    if set(baseline["model"]) != {"naive_bayes", "logistic_regression"}:
        raise ValueError("Member 2 comparison.csv is missing required baseline rows.")
    baseline["representation"] = "CountVectorizer"
    baseline["experiment"] = "Member 2 baseline"
    return baseline


def member4_save_comparison_chart(comparison, output_path):
    plot_data = comparison[
        comparison["source"].isin(["reproduction", "member4_tfidf"])
    ].drop_duplicates(subset=["model", "representation"], keep="last").copy()
    labels = [f"{row.model}\n{row.representation}" for row in plot_data.itertuples()]
    x_values = np.arange(len(plot_data))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    ax.bar(x_values - width / 2, plot_data["accuracy"], width, label="Accuracy")
    ax.bar(x_values + width / 2, plot_data["spam_f1"], width, label="Spam F1")
    ax.set(
        ylabel="Score", title="CountVectorizer and TF-IDF test performance",
        xticks=x_values, xticklabels=labels, ylim=(0, 1.05)
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def member4_build_error_analysis(test_frame, predictions, prediction_columns):
    errors = []
    for model_name, prediction_column in prediction_columns.items():
        joined = test_frame[["source_row_id", "text", "clean_text", "spam"]].copy()
        joined["predicted_spam"] = predictions[prediction_column].to_numpy()
        wrong = joined[joined["spam"] != joined["predicted_spam"]]
        for row in wrong.itertuples(index=False):
            actual = int(row.spam)
            predicted = int(row.predicted_spam)
            errors.append({
                "model": model_name,
                "source_row_id": int(row.source_row_id),
                "actual_label": actual,
                "predicted_label": predicted,
                "error_type": "false_positive" if actual == 0 else "false_negative",
                "text": row.text,
                "clean_text": row.clean_text,
            })
    return pd.DataFrame(errors, columns=[
        "model", "source_row_id", "actual_label", "predicted_label",
        "error_type", "text", "clean_text"
    ])


def member4_save_error_summary(errors, output_path):
    if errors.empty:
        summary = pd.DataFrame(columns=[
            "model", "false_positives", "false_negatives", "total_errors"
        ])
    else:
        summary = errors.pivot_table(
            index="model", columns="error_type", values="source_row_id",
            aggfunc="count", fill_value=0
        ).reset_index()
        for column in ["false_positive", "false_negative"]:
            if column not in summary.columns:
                summary[column] = 0
        summary = summary.rename(columns={
            "false_positive": "false_positives",
            "false_negative": "false_negatives",
        })
        summary["total_errors"] = summary["false_positives"] + summary["false_negatives"]
    summary.to_csv(output_path, index=False)
    return summary


def member4_write_report(comparison, selections, error_summary, report_path):
    lines = [
        "# Member 4: TF-IDF Improvement and Evaluation", "",
        "## Experimental method", "",
        "The experiment uses Member 1's fixed training and test split. The original "
        "cleaning and CountVectorizer steps are retained, and a TfidfTransformer "
        "is added after count-vector construction. The vectorizer and IDF weights "
        "are fitted within each cross-validation training fold to avoid leakage.", "",
        "Naive Bayes uses MultinomialNB(alpha=1.0), evaluated with five-fold "
        "stratified CV. Logistic Regression is refitted with the hyperparameters "
        "selected by Member 2's completed five-fold GridSearchCV experiment; "
        "the selected settings and CV score are recorded in Member 2's run.json.", "",
        "## Test-set results", "",
        "| Model | Representation | Accuracy | Spam precision | Spam recall | Spam F1 | FP | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples():
        lines.append(
            f"| {row.model} | {row.representation} | {row.accuracy:.4f} | "
            f"{row.spam_precision:.4f} | {row.spam_recall:.4f} | "
            f"{row.spam_f1:.4f} | {int(row.false_positives)} | "
            f"{int(row.false_negatives)} |"
        )
    lines += ["", "## Cross-validation selections", ""]
    for model_name, details in selections.items():
        lines.append(
            f"- **{model_name}:** mean validation spam F1 "
            f"{details['mean_cv_spam_f1']:.4f}; selected parameters "
            f"`{details['selected_parameters']}`."
        )
    lines += [
        "", "## Error analysis", "",
        "`error_analysis.csv` lists false positives (legitimate emails predicted "
        "as spam) and false negatives (spam predicted as legitimate) for the "
        "Member 4 TF-IDF models.", "",
        "| Model | False positives | False negatives | Total errors |",
        "|---|---:|---:|---:|",
    ]
    if error_summary.empty:
        lines.append("| No errors recorded | 0 | 0 | 0 |")
    else:
        for row in error_summary.itertuples():
            lines.append(
                f"| {row.model} | {row.false_positives} | "
                f"{row.false_negatives} | {row.total_errors} |"
            )
    lines += [
        "", "## Interpretation", "",
        "Compare CountVectorizer and TF-IDF separately for each classifier. "
        "Higher spam recall means fewer spam emails were missed; higher spam "
        "precision means fewer legitimate emails were incorrectly flagged. "
        "Accuracy alone should not determine the preferred model. Inspect the "
        "misclassified examples in `error_analysis.csv` before drawing conclusions.", "",
        "CountVectorizer metrics are imported from Member 2's saved comparison. "
        "TF-IDF metrics are generated by this Member 4 run.", "",
    ]
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def member4_run(output_dir, jobs):
    train_frame, train_hash = member4_read_shared_split("train")
    test_frame, test_hash = member4_read_shared_split("test")
    if set(train_frame["source_row_id"]).intersection(test_frame["source_row_id"]):
        raise ValueError("Member 1 train and test source_row_id values overlap.")
    if set(train_frame["clean_text"]).intersection(test_frame["clean_text"]):
        raise ValueError("Member 1 train and test clean_text values overlap.")

    with threadpool_limits(limits=1):
        models, selections = member4_fit_tfidf_models(train_frame, jobs)

    model_dir = output_dir / "models"
    confusion_dir = output_dir / "confusion_matrices"
    model_dir.mkdir(parents=True, exist_ok=True)
    confusion_dir.mkdir(parents=True, exist_ok=True)
    y_test = test_frame["spam"].to_numpy(dtype=np.int64)
    predictions = test_frame[["source_row_id", "spam"]].copy()
    prediction_columns = {}
    tfidf_rows = []

    for model_name, model in models.items():
        predicted = model.predict(test_frame["text"])
        spam_scores = model.predict_proba(test_frame["text"])[:, 1]
        metrics = member4_calculate_metrics(y_test, predicted, spam_scores)
        tfidf_rows.append({
            "model": model_name.replace("_tfidf", ""),
            "source": "member4_tfidf",
            "representation": "TF-IDF",
            "experiment": "Member 4 extension",
            **metrics,
        })
        prediction_column = f"{model_name}_predicted_label"
        score_column = f"{model_name}_spam_score"
        predictions[prediction_column] = predicted
        predictions[score_column] = spam_scores
        prediction_columns[model_name] = prediction_column
        member4_save_confusion_matrix(y_test, predicted, model_name, confusion_dir)
        joblib.dump(model, model_dir / f"{model_name}.joblib", compress=3)

    predictions.to_csv(output_dir / "predictions.csv", index=False)
    count_baselines = member4_load_count_baselines()
    comparison = pd.concat([count_baselines, pd.DataFrame(tfidf_rows)], ignore_index=True, sort=False)
    comparison.to_csv(output_dir / "comparison.csv", index=False, float_format="%.8f")
    member4_save_comparison_chart(comparison, output_dir / "performance_comparison.png")

    errors = member4_build_error_analysis(test_frame, predictions, prediction_columns)
    errors.to_csv(output_dir / "error_analysis.csv", index=False)
    error_summary = member4_save_error_summary(errors, output_dir / "error_analysis_summary.csv")

    metadata = {
        "project_role": "Member 4 - TF-IDF improvement and evaluation",
        "positive_class": 1,
        "label_mapping": {"ham": 0, "spam": 1},
        "tfidf_method": "Member 1 cleaning and CountVectorizer inside each CV fold, followed by sklearn TfidfTransformer",
        "cv": {
            "folds": MEMBER4_FOLDS, "stratified": True, "shuffle": True,
            "seed": MEMBER4_SEED, "selection_metric": "spam_f1"
        },
        "shared_split": {
            "train_rows": len(train_frame), "test_rows": len(test_frame),
            "train_csv_sha256": train_hash, "test_csv_sha256": test_hash
        },
        "models": selections,
        "python": platform.python_version(),
        "packages": {},
        "note": "CountVectorizer baseline metrics are read from Member 2's existing comparison.csv; those files are not modified."
    }
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "matplotlib", "threadpoolctl"]:
        try:
            metadata["packages"][package] = version(package)
        except PackageNotFoundError:
            metadata["packages"][package] = "not installed"
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    member4_write_report(comparison, selections, error_summary, output_dir / "member4_report.md")

    print("\nMember 4 test-set comparison:")
    print(comparison[[
        "model", "source", "representation", "accuracy", "spam_precision",
        "spam_recall", "spam_f1", "false_positives", "false_negatives"
    ]].to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def member4_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=MEMBER4_ROOT / "results" / "member4",
        help="New output directory; existing directories are never overwritten."
    )
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="Parallel CV jobs (default 1 for reproducibility)."
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.output.exists():
        parser.error(f"Output already exists; choose another path: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".member4_run_", dir=args.output.parent) as staging_root:
        staging_output = Path(staging_root) / "run"
        staging_output.mkdir()
        member4_run(staging_output, args.jobs)
        staging_output.rename(args.output)
    print(f"\nAll Member 4 outputs saved to: {args.output}")


if __name__ == "__main__":
    member4_main()

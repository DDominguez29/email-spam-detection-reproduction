# Member 4 TF-IDF Evaluation

Member 4 evaluates TF-IDF extensions for Naive Bayes and logistic regression using Member 1's shared training and test split. The experiment compares the TF-IDF models with Member 2's CountVectorizer baselines and generates evaluation metrics, confusion matrices, and error-analysis summaries. [Paper, Tables 1 and 2](https://doi.org/10.1016/j.procs.2021.06.056) · [Shared data](../member1_handoff/DATASET.md)

## Results

The experiment evaluates both TF-IDF models on the same 1,101-email test split and places their results beside Member 2's CountVectorizer baselines:

| Model | Representation | Accuracy | Spam precision | Spam recall | Spam F1 | ROC AUC | True negatives | False positives | False negatives | True positives |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Bayes | CountVectorizer | 99.55% | 99.26% | 98.90% | 99.08% | 99.98% | 826 | 2 | 3 | 270 |
| Naive Bayes | TF-IDF | 89.19% | 100.00% | 56.41% | 72.13% | 99.76% | 828 | 0 | 119 | 154 |
| Logistic regression | CountVectorizer | 99.18% | 97.83% | 98.90% | 98.36% | 99.92% | 822 | 6 | 3 | 270 |
| Logistic regression | TF-IDF | 99.55% | 98.91% | 99.27% | 99.09% | 99.99% | 825 | 3 | 2 | 271 |

For Naive Bayes, the TF-IDF configuration produced no false-positive spam predictions but missed 119 of the 273 actual spam emails. Its high precision therefore comes with substantially lower spam recall than the CountVectorizer baseline. For logistic regression, TF-IDF improved the shared-test spam F1 from 98.36% to 99.09% and reduced total errors from nine to five.

These are the results for the configurations evaluated in this run. They show that the effect of TF-IDF differs by classifier; accuracy alone should not determine which model is preferred. [Member 2 comparison](../results/member2/comparison.csv) · [Member 4 comparison](../results/member4/comparison.csv)

## Implementation details

The experiment uses Member 1's cleaning and CountVectorizer pipeline, followed by scikit-learn's `TfidfTransformer`. The vectorizer and IDF weights are fitted within each cross-validation training fold to avoid information leakage. The script validates the CSV row IDs and labels against Member 1's saved split artifacts before fitting the models.

- **Naive Bayes** uses `MultinomialNB(alpha=1.0)` and five-fold stratified cross-validation with shuffle seed 42. Its mean validation spam F1 was 0.7375.
- **Logistic regression** reuses the hyperparameters selected by Member 2's five-fold `GridSearchCV` run (`C=1000.0`, `l1_ratio=0.0`) and refits the model using TF-IDF features. Its recorded mean validation spam F1 was 0.9829.
- **Evaluation** reports accuracy, spam precision, spam recall, spam F1, ROC AUC, and confusion-matrix counts. The experiment also creates comparison charts, confusion matrices, predictions, and error-analysis summaries.

The shared test split is used only for final evaluation. Parameter selection should use training-fold validation rather than test-set performance.

## Reproduce the run

From the repository root, install the dependencies and run the experiment:

```powershell
py -m pip install -r member1_handoff/requirements.txt
py -m pip install threadpoolctl
py -m member4.tfidf_experiment
```

The script writes its outputs to `results/member4/`. To use a different output directory for another run:

```powershell
py -m member4.tfidf_experiment --output results/member4_run2
```

The script does not overwrite an existing output directory. Choose a new path for each rerun. The experiment also reads Member 2's `results/member2/comparison.csv` and `results/member2/run.json`; those files are not modified.

## Generated outputs

The experiment generates the following files under the selected output directory:

- `comparison.csv` contains the Member 4 TF-IDF metrics alongside Member 2's CountVectorizer baselines.
- `performance_comparison.png` visualizes the test-set comparison.
- `confusion_matrices/` contains a confusion-matrix image for each TF-IDF model.
- `error_analysis_summary.csv` summarizes false positives and false negatives by model.
- `member4_report.md` contains a written summary of the experimental method and results.
- `run.json` records the run configuration, split hashes, package versions, and cross-validation selections.
- `models/` contains the saved fitted model files.
- `predictions.csv` contains the test-row IDs, true labels, predicted labels, and spam scores.
- `error_analysis.csv` contains the misclassified email examples, including their text. Review this file carefully before sharing or committing it.

## Repository and data notes

- Run the module from the repository root so the `member1_handoff`, `member2`, and `member4` packages can be imported.
- The experiment requires Member 1's processed train/test data and saved split artifacts, plus Member 2's `results/member2/comparison.csv` and `results/member2/run.json`.
- Do not commit the shared dataset, split artifacts, saved model binaries, or per-email prediction/error files unless the team explicitly agrees to share them. In particular, `error_analysis.csv` contains email text.

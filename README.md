# Email Spam Detection Reproduction

The team reproduces the six classifiers in *Evaluating the Effectiveness of Machine Learning Methods for Spam Detection* using a shared email dataset and test split. The project includes the paper-grid baselines and experiments with TF-IDF and wider search grids. [Kontsewaya et al. (2021)](https://doi.org/10.1016/j.procs.2021.06.056)

## Project contributions

- **Member 1** prepared the [shared dataset and preprocessing pipeline](member1_handoff/DATASET.md).
- **Member 2** reproduced Naive Bayes, logistic regression, and SVM and tested a TF-IDF extension. The plan, results, and report links are below.
- **Member 3** reproduced KNN, decision tree, and random forest and tested expanded configurations. [Member 3 methods, results, and run commands](member3/README.md) · [Member 3 report excerpt](reports/member3_report_excerpt.md)

## Member 2 Experiment Plan

1. Verify Member 1's shared data, split membership, and sparse count matrices. Use the same 4,403 training emails and 1,101 test emails as the rest of the team.
2. Train Multinomial Naive Bayes with fixed smoothing. Search Table 1's logistic regression and SVM settings using five stratified training folds and spam F1. Learn the vocabulary anew within each fold.
3. Test TF-IDF weighting for logistic regression with the same folds, search grid, and shared test emails. Compare spam F1, false positives, and missed spam as well as the other paper metrics.
4. Use the report draft for the group report. For the presentation, show the three paper-versus-reproduction rows and the paired count-versus-TF-IDF comparison. State the difference in dataset size when discussing the paper's scores.

## Member 2 Shared Test Results

| Model | Paper spam F1 | Shared test spam F1 | Shared test accuracy | Ham flagged | Spam missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 98% | 99.08% | 99.55% | 2 | 3 |
| Logistic regression, counts | 97% | 98.36% | 99.18% | 6 | 3 |
| SVM, counts | 96% | 97.62% | 98.82% | 7 | 6 |
| Logistic regression, TF-IDF | — | 99.09% | 99.55% | 3 | 2 |

On the 1,101 shared test emails, TF-IDF reduced logistic regression's errors from nine to five. The paper used 5,695 emails after deduplication, compared with 5,504 in the team's cleaned dataset. Its rounded scores provide a reference across the two splits. [Paper, Table 2](https://doi.org/10.1016/j.procs.2021.06.056) · [Full comparison](results/member2/comparison.csv)

## Run the Member 2 Experiment

From the repository root with Python 3.14, install the versions in Member 1's handoff and run the training module.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r member1_handoff/requirements.txt
.\.venv\Scripts\python.exe -m member2.train
```

The training module defaults to `results/member2`. To reproduce the included run, pass a fresh output directory.

```powershell
.\.venv\Scripts\python.exe -m member2.train --output results/member2-rerun
```

`--jobs` controls the number of simultaneous cross-validation fits. Training requires the shared split CSVs and matching label and row ID arrays. In this workspace the complete 26-file handoff is at `member1_handoff/` and matches the supplied copy byte for byte. If moving the code to another computer, copy the data and artifacts from the original handoff into the same locations. [Dataset details](member1_handoff/DATASET.md)

## Member 2 Deliverables

- [Proposed Methods and Algorithms](reports/proposed_methods_and_algorithms.md) is the draft for the group report.
- [Training module](member2/train.py) fits the three baselines and the TF-IDF extension. Each fitted model includes the raw-text preprocessing steps.
- [Paper and test-set comparison](results/member2/comparison.csv) includes accuracy, spam precision, recall, F1, ROC AUC, and local confusion counts. [Run details](results/member2/run.json) record the input hashes, software versions, and all validation-fold scores.
- The local run directory also contains `models/*.joblib` and `predictions.csv`. Predictions are keyed by Member 1's original row IDs and contain labels and scores. Use the matching environment to load the fitted pipelines.

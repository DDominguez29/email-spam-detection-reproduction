# Email Spam Detection Reproduction

The team reproduces the six classifiers in *Evaluating the Effectiveness of Machine Learning Methods for Spam Detection* using a shared email dataset and test split. The project includes the paper-grid baselines and experiments with TF-IDF and wider search grids. [Kontsewaya et al. (2021)](https://doi.org/10.1016/j.procs.2021.06.056)

## Project contributions

- **Member 1** prepared the [shared dataset and preprocessing pipeline](member1_handoff/DATASET.md).
- **Member 2** reproduced Naive Bayes, logistic regression, and SVM and tested a TF-IDF extension. The plan and results are below.
- **Member 3** reproduced KNN, decision tree, and random forest and tested expanded configurations. [Member 3 methods, results, and run commands](member3/README.md) · [Member 3 report excerpt](reports/member3_report_excerpt.md)
- **Member 4** evaluated TF-IDF extensions for Naive Bayes and logistic regression, compared them with the shared CountVectorizer baselines, and prepared error-analysis outputs. [Member 4 methods, results, and run commands](member4/README.md)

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

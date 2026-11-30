# Member 3 KNN and Tree Models

Member 3 reproduced K-nearest neighbors (KNN), decision tree, and random forest using the paper's grids, then searched a wider set of configurations. Both runs use Member 1's 4,403 training emails and 1,101 test emails. [Paper, Tables 1 and 2](https://doi.org/10.1016/j.procs.2021.06.056) · [Shared data](../member1_handoff/DATASET.md)

## Results

| Model | Paper accuracy | Baseline accuracy | Expanded accuracy | Gain (percentage points) | Baseline spam F1 | Expanded spam F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KNN | 90% | 90.46% | 99.18% | +8.72 | 77.52% | 98.34% |
| Decision tree | 94% | 93.01% | 96.55% | +3.54 | 87.10% | 93.24% |
| Random forest | 84% | 83.74% | 98.91% | +15.17 | 51.23% | 97.83% |

KNN had the highest accuracy among Member 3's expanded configurations. Random forest gained the most and cut missed spam from 179 to 3, with false spam flags rising from 0 to 9. Its baseline precision of 100% came from correctly flagging 94 spam emails out of 273 while missing the other 179.

The expanded KNN and Member 2's count-based logistic regression each classified 1,092 of 1,101 test emails correctly. KNN flagged two legitimate emails and missed seven spam emails. Logistic regression flagged six legitimate emails and missed three spam emails. The two members used the same test split, with accuracy as Member 3's training-fold selection metric and spam F1 as Member 2's. [Member 2 results](../results/member2/comparison.csv)

## Implementation details for the report

The scripts use five shuffled, stratified training folds with seed 42. They fit the vocabulary in each training fold and select the configuration by mean validation accuracy. The expanded search includes the original grid. It then selects a spam threshold from out-of-fold training predictions and evaluates once on the shared test set.

- **KNN** uses three neighbors, cosine distance, and distance-weighted votes. Its selected text representation uses binary word counts followed by TF-IDF. The inverse document frequency weights reduce the contribution of common words. Cosine distance compares the directions of the resulting vectors. The selected spam threshold was 0.35 and gave the same test accuracy as the default decision rule. [TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html)
- **Decision tree** uses entropy splits, unrestricted depth, a spam class weight of 1.5 relative to ham, and a vocabulary that requires a term to appear in at least two training documents. Its selected threshold was 0.50.
- **Random forest** uses 250 trees, unrestricted depth, 3% of the features considered at each split, and the same two-document vocabulary minimum. Its selected threshold was 0.50.

The accuracy gains measure each expanded configuration as a whole. The [report excerpt](../reports/member3_report_excerpt.md) preserves Member 3's submitted wording.

## Reproduce the runs

From the repository root, use the existing Python environment with the versions pinned in `requirements.txt`. Both commands read Member 1's shared split. These example output paths keep the submitted CSVs available for comparison.

```powershell
.\.venv\Scripts\python.exe -m member3.run_spam_models --output-dir tmp/member3-baseline
.\.venv\Scripts\python.exe -m member3.run_optimized_spam_models --baseline tmp/member3-baseline/model_comparison.csv --output-dir tmp/member3-optimized
```

- [Baseline comparison](../results/member3/baseline/model_comparison.csv) includes the paper's metrics, test metrics, and error counts. [Baseline tuning history](../results/member3/baseline/tuning_history.csv) lists each paper-grid candidate and its fold scores.
- [Expanded comparison](../results/member3/optimized/optimized_model_comparison.csv) includes the selected settings, classification thresholds, and test metrics.

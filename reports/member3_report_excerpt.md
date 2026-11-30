# Member 3 Report Excerpt

Transcribed from the supplied report screenshots.

K-nearest Neighbors classifies emails using labels of other close emails the model was trained on. A Decision Tree learns the sequence of feature splits that lead to a predicted class.A Random Forest trains multiple decision trees on randomized samples. Each split considers a random subset of features, then averages the class probabilities.

For implementation, we reproduced each classifier using the published hyperparameter grid from the paper. We selected settings by dividing the training emails into 5 groups. for each setting, we trained on 4 groups and checked accuracy on the 5th, then rotated all the groups. We selected the setting with the highest accuracy on average, refit the model on all training emails, then evaluated on the separate test set. On the 1,101 test emails, our reproduction ranked the models the same as the paper. Decision Tree, KNN, then Random forest. All accuracies were within one percent of the published values for these 3 models.

| Model | Run | Accuracy | Precision | Recall | F-measure | ROC area |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KNN | paper | 90% | 0.91 | 0.63 | 0.74 | 0.95 |
| | reproduced | 90.46% | 0.933 | 0.663 | 0.775 | 0.950 |
| Dec Tree | paper | 94% | 0.82 | 0.96 | 0.88 | 0.95 |
| | reproduced | 93.01% | 0.802 | 0.952 | 0.871 | 0.942 |
| R forest | paper | 84% | 1.00 | 0.28 | 0.42 | 0.99 |
| | reproduced | 83.74% | 1.00 | 0.344 | 0.512 | 0.975 |

We also did a pass at improving the score by fine tuning values more

- KNN used 3 neighbors instead of 5 and gave closer emails more weight. We switched to cosine distance from euclidean, giving rarer words more weight
- Decision Tree used entropy for splits, removed the depth limit of 9, and gave spam emails 1.5 times the training weight of legitimate emails
- Random Forest increased from 10 to 250 trees, removed the depth limit of 10, and considered 3% of the vocabulary at each split.

| Model | Accuracy | Precision | Recall | F-measure | ROC area |
| --- | ---: | ---: | ---: | ---: | ---: |
| KNN | 99.18% | 0.993 | 0.974 | 0.983 | 0.998 |
| Dec Tree | 96.55% | 0.907 | 0.960 | 0.932 | 0.964 |
| R forest | 98.91% | 0.968 | 0.989 | 0.978 | 0.999 |

Random Forest gained the most accuracy, and KNN reached the highest accuracy.

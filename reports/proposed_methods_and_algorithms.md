# Proposed Methods and Algorithms

We reproduced three supervised approaches to email spam detection from Kontsewaya, Antonov, and Artamonov (2021). The task is to classify each email as ham (0) or spam (1) using its text. We trained Multinomial Naive Bayes, logistic regression, and a support vector machine on a common representation, then tested whether TF-IDF weighting improved logistic regression. [Kontsewaya et al. (2021), Sections 3.2 and 4.1](https://doi.org/10.1016/j.procs.2021.06.056)

## Shared preprocessing and data split

The team used a fixed, stratified 80/20 split with random seed 42. The training set contained 4,403 emails, including 1,093 spam messages. The test set contained 1,101 emails, including 273 spam messages. The shared preprocessing converted text to lowercase, deleted digits and ASCII punctuation, and removed English stopwords. We represented each message as a sparse vector of individual word counts using `CountVectorizer`, with a minimum token length of two characters. Fitting the vectorizer on the full training set produced 29,978 features.

The paper retained 5,695 emails after deduplication. The team removed 191 additional messages that became identical after text cleaning, leaving 5,504. The paper describes both binary indicators and token counts, so we used the counts provided by the shared pipeline. These choices affect comparability with the published scores. No identical cleaned texts crossed the shared split. Three test messages had count vectors identical to training examples, since distinct texts can produce the same bag of words. We retained those messages in the shared test set.

## Classification algorithms

| Algorithm | How it predicts spam | Settings |
| --- | --- | --- |
| Multinomial Naive Bayes | Scores each class by adding its log prior to the log probabilities of the observed word occurrences. It treats those occurrences as independent given the class. | Add-one smoothing (α = 1), with class priors estimated from the training labels. The paper gives no tuning grid or specific Naive Bayes variant. |
| Logistic regression | Learns a weighted sum of word features and converts it to an estimated spam probability with the logistic function. | L1 and L2 regularization, with C in {0.001, 0.01, 0.1, 1, 10, 100, 1000}. We used the `liblinear` solver because it supports both penalties for binary classification. |
| Support vector machine | Uses a maximum-margin decision boundary. The linear kernel gives a linear boundary, while the radial basis function (RBF) kernel permits nonlinear separation. | Linear and RBF kernels, with C in {1, 10, 100, 1000}. For RBF, γ in {1, 0.1, 0.001, 0.0001}. Gamma has no effect on the linear kernel. |

We used the logistic regression and SVM ranges from Table 1. In both models, a larger C weakens regularization. The implementation uses scikit-learn's `l1_ratio=1` for L1 and `l1_ratio=0` for L2. [Paper, Table 1](https://doi.org/10.1016/j.procs.2021.06.056) · [LogisticRegression documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) · [SVC documentation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)

## TF-IDF extension

We tested whether term frequency–inverse document frequency (TF-IDF) improved logistic regression by reducing the influence of words that occur in many training emails. The transformer multiplied each raw count by a smoothed inverse document frequency and normalized each message vector to unit L2 length. We used the same cleaned text, word vocabulary rules, logistic regression grid, and evaluation split for both logistic regression variants. This comparison tests the effect of changing the feature representation, including its normalization. [TfidfTransformer documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html)

## Model selection and evaluation

We selected settings by mean spam F1 across five stratified, shuffled training folds with seed 42. Spam F1 balances spam precision and recall in a dataset where about one quarter of messages are spam. Within each fold, the vocabulary and, where applicable, inverse document frequencies were learned from the fold's training portion. We evaluated Naive Bayes on the same folds with its settings fixed. The paper specifies grid search but leaves the fold count and selection metric unspecified.

We refit each selected configuration on all training emails and evaluated it on the shared test set. We report accuracy, spam precision, spam recall, spam F1, and ROC AUC to align with the measures in Table 2. ROC AUC uses the continuous decision scores for logistic regression and SVM and the spam log odds for Naive Bayes. We also report the number of legitimate emails incorrectly flagged and the number of spam emails missed so the models' error trade-offs are visible. [Paper, Table 2](https://doi.org/10.1016/j.procs.2021.06.056)

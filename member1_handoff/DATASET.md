# Member 1 — Dataset and preprocessing

## Dataset and scope

Input: `data/raw/emails.csv`, extracted unchanged from the supplied archive. Dataset source supplied by the project owner: [Kaggle — Spam filter](https://www.kaggle.com/datasets/karthickveerakumar/spam-filter/data). Its row counts, columns, class totals, and exact duplicate count agree with the paper. Byte-for-byte equivalence with the original research download has not been established; the supplied file's SHA-256 is recorded in `reports/summary.json`. The archive contains no dataset license statement; the Kaggle listing remains the provenance reference.

Research reference: Kontsewaya, Antonov, and Artamonov (2021), *Evaluating the Effectiveness of Machine Learning Methods for Spam Detection*, Procedia Computer Science 190, 479–486. [Publisher](https://doi.org/10.1016/j.procs.2021.06.056); [author preprint consulted](https://easychair.org/publications/preprint/Th28/open), Sections 4–4.1.

The paper describes 5,728 emails, 4,360 ham and 1,368 spam; exact deduplication leaves 5,695. It specifies lowercase conversion, number/punctuation/stopword removal, tokenization, CountVectorizer, and an 80/20 split. It does not specify a seed, stopword-list version, or complete vectorizer parameters, and its description mixes binary and token-count terminology. This package follows those documented stages, with explicit implementation choices rather than claiming an exact replication.

## Observed data

| Stage | Emails | Ham (0) | Spam (1) |
|---|---:|---:|---:|
| Supplied file | 5,728 | 4,360 | 1,368 |
| Final cleaned data | 5,504 | 4,138 | 1,366 |
| Shared training set | 4,403 | 3,310 | 1,093 |
| Shared test set | 1,101 | 828 | 273 |

No missing text or invalid labels were found. There are 33 exact duplicates and 191 additional duplicate cleaned texts after exact deduplication. No conflicting cleaned-text labels or empty tokenized messages were found. The raw spam proportion is 23.88%; the cleaned spam proportion is 24.82%. This is an imbalanced dataset.

## Implemented workflow

Input validation → exact duplicate removal → lowercase conversion → digit deletion → ASCII punctuation deletion → whitespace tokenization → removal of bundled NLTK English stopwords → cleaned-text deduplication → stratified train/test split → training-only vocabulary fitting → test transformation.

The first source row is retained for duplicate groups. Conflicting cleaned-text labels, invalid labels, blank text, and empty token sequences are excluded if encountered. Every exclusion appears in `reports/removal_audit.csv`. The extra cleaned-text deduplication is a project improvement and changes the sample size relative to the paper. `exact_deduplicated.csv` preserves the 5,695-row intermediate dataset for comparison; it is not the shared model input.

Deletion of punctuation can join adjacent strings, e.g. `offer-now` becomes `offernow`; this is an explicit implementation choice. The `Subject` prefix is retained. No stemming, lemmatization, oversampling, or TF-IDF is applied.

## Shared representation

- Seed: 42; stratification by label; test fraction 0.20 (rounded by scikit-learn).
- CountVectorizer: word unigrams, integer occurrence counts (`binary=False`), tokens of at least two word characters, `min_df=1`, `max_df=1.0`, no vocabulary cap. Lowercasing and stopword removal occur in the cleaning stage.
- Vocabulary: 29,978 features; training matrix shape `(4403, 29978)`; test matrix shape `(1101, 29978)`.
- CSR sparse matrices retain counts without allocating dense arrays. No all-zero rows occurred.
- Identical cleaned text does not cross the split. Near duplicates, sender groups, and time leakage are not assessed; no sender or timestamp columns are supplied.

Splitting before learning the vocabulary follows [scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html). Counts and token behavior follow the [CountVectorizer API](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html).

## File and interface contract

| File | Content |
|---|---|
| `data/raw/emails.csv` | Unmodified input (`text`, `spam`) |
| `data/processed/clean_emails.csv` | Final records in retained source order |
| `data/processed/train.csv`, `test.csv` | Shared split in matrix/label order |
| `data/processed/exact_deduplicated.csv` | Intermediate paper-size dataset |
| `artifacts/X_train.npz`, `X_test.npz` | Sparse feature matrices |
| `artifacts/y_train.npy`, `y_test.npy` | Integer labels; spam is positive class 1 |
| `artifacts/train_row_ids.npy`, `test_row_ids.npy` | Source record IDs aligned with matrices |
| `artifacts/preprocessor.joblib` | Fitted raw-text cleaning/vectorization pipeline |
| `artifacts/feature_names.json` | Token list in feature-column order |
| `reports/summary.json` | Counts, settings, versions, source/resource hashes |
| `reports/removal_audit.csv` | Excluded source IDs, reasons, retained duplicate IDs |
| `reports/*.png` | Class counts, training text lengths, training token frequencies |

Processed CSV columns: `source_row_id` is a zero-based record index in the original CSV (not a physical line number); `text` is original email text; `spam` is the target; `clean_text` is normalized text. `load_data.load_shared_data()` returns `(X_train, X_test, y_train, y_test)`. `preprocessing.make_preprocessor()` returns an unfitted raw-text pipeline suitable for inclusion inside cross-validation. `prepare.py` regenerates outputs from the bundled input and stopwords.

For model selection, the valid input is training text with an unfitted preprocessor inside each CV fold. The precomputed training matrix uses a vocabulary fitted on the entire training set, so it is intended for final model fitting with already-selected parameters. The shared test set is reserved for final evaluation. Classifier training, tuning, and performance comparisons are outside this Member 1 deliverable.

## Reproducibility and resources

`requirements.txt` records the tested library versions. The Python version was 3.14.0. The bundled stopwords were retrieved from the [NLTK data repository](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/stopwords.zip); resource documentation is in `resources/STOPWORDS_README.txt`. These are a current snapshot, not a verified 2021 snapshot. The actual stopwords and their hash are bundled, so regeneration does not download a changing list.

Validation includes row-count reconciliation, disjoint source IDs and cleaned texts, vocabulary equality with training tokens, matrix/label alignment, and saved-pipeline transformation consistency. Results are in `reports/validation.json`.

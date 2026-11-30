from pathlib import Path
import hashlib
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import save_npz
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from preprocessing import clean_text, make_preprocessor

ROOT = Path(__file__).resolve().parent

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def counts(frame):
    return {str(k): int(v) for k, v in frame.spam.value_counts().sort_index().items()}

def main():
    for name in ['data/processed', 'artifacts', 'reports']:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    raw_path = ROOT / 'data/raw/emails.csv'
    raw = pd.read_csv(raw_path, keep_default_na=False)
    if list(raw.columns) != ['text', 'spam']:
        raise ValueError('Expected exactly text and spam columns')
    raw.insert(0, 'source_row_id', np.arange(len(raw)))
    labels = pd.to_numeric(raw.spam, errors='coerce')
    valid = labels.isin([0, 1]) & raw.text.str.strip().ne('')
    audit = []
    for row in raw.loc[~valid].itertuples():
        audit.append({'source_row_id': row.source_row_id, 'reason': 'missing_text_or_invalid_label', 'kept_source_row_id': ''})
    data = raw.loc[valid].copy()
    data['spam'] = labels.loc[valid].astype(int)
    first = {}
    duplicate_ids = []
    for row in data.itertuples():
        key = (row.text, row.spam)
        if key in first:
            duplicate_ids.append(row.source_row_id)
            audit.append({'source_row_id': row.source_row_id, 'reason': 'exact_duplicate', 'kept_source_row_id': first[key]})
        else:
            first[key] = row.source_row_id
    data = data.loc[~data.source_row_id.isin(duplicate_ids)].copy()
    exact_rows = len(data)
    data['clean_text'] = data.text.map(clean_text)
    data.to_csv(ROOT / 'data/processed/exact_deduplicated.csv', index=False)
    conflicts = set(data.groupby('clean_text').spam.nunique().loc[lambda x: x > 1].index)
    first = {}
    kept = []
    analyzer = make_preprocessor().named_steps['counts'].build_analyzer()
    for row in data.itertuples():
        reason = None
        reference = ''
        if row.clean_text in conflicts:
            reason = 'conflicting_cleaned_labels'
        elif not analyzer(row.clean_text):
            reason = 'empty_after_tokenization'
        elif row.clean_text in first:
            reason = 'cleaned_duplicate'
            reference = first[row.clean_text]
        else:
            first[row.clean_text] = row.source_row_id
            kept.append(row.source_row_id)
        if reason:
            audit.append({'source_row_id': row.source_row_id, 'reason': reason, 'kept_source_row_id': reference})
    data = data.loc[data.source_row_id.isin(kept)].copy()
    train, test = train_test_split(data, test_size=.2, stratify=data.spam, random_state=42)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    pipeline = make_preprocessor()
    X_train = pipeline.fit_transform(train.text)
    X_test = pipeline.transform(test.text)
    for name, frame, matrix in [('train', train, X_train), ('test', test, X_test)]:
        frame.to_csv(ROOT / f'data/processed/{name}.csv', index=False)
        save_npz(ROOT / f'artifacts/X_{name}.npz', matrix)
        np.save(ROOT / f'artifacts/y_{name}.npy', frame.spam.to_numpy())
        np.save(ROOT / f'artifacts/{name}_row_ids.npy', frame.source_row_id.to_numpy())
    data.to_csv(ROOT / 'data/processed/clean_emails.csv', index=False)
    pd.DataFrame(audit, columns=['source_row_id','reason','kept_source_row_id']).to_csv(ROOT / 'reports/removal_audit.csv', index=False)
    joblib.dump(pipeline, ROOT / 'artifacts/preprocessor.joblib')
    vocab = pipeline.named_steps['counts'].get_feature_names_out()
    (ROOT / 'artifacts/feature_names.json').write_text(json.dumps(vocab.tolist()), encoding='utf-8')
    summary = {
        'raw_rows': len(raw), 'raw_class_counts': counts(raw), 'invalid_rows': int((~valid).sum()),
        'exact_duplicates_removed': len(duplicate_ids), 'exact_deduplicated_rows': exact_rows,
        'final_rows': len(data), 'final_class_counts': counts(data),
        'removal_reasons': pd.Series([x['reason'] for x in audit]).value_counts().to_dict(),
        'train_rows': len(train), 'test_rows': len(test), 'train_class_counts': counts(train), 'test_class_counts': counts(test),
        'vocabulary_size': len(vocab), 'train_nnz': X_train.nnz, 'test_nnz': X_test.nnz,
        'train_zero_vectors': int((X_train.getnnz(axis=1)==0).sum()), 'test_zero_vectors': int((X_test.getnnz(axis=1)==0).sum()),
        'seed': 42, 'test_fraction': .2, 'stratified': True, 'binary_counts': False,
        'raw_sha256': sha256(raw_path), 'stopwords_sha256': sha256(ROOT / 'resources/english_stopwords.txt'),
        'python': platform.python_version(),
        'versions': {m: importlib.metadata.version(m) for m in ['numpy','pandas','scipy','scikit-learn','joblib','matplotlib']}}
    (ROOT / 'reports/summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    assert len(data) + len(audit) == len(raw)
    assert set(train.source_row_id).isdisjoint(test.source_row_id)
    assert set(train.clean_text).isdisjoint(test.clean_text)
    assert X_train.shape[1] == X_test.shape[1] == len(vocab)
    assert len(train) + len(test) == len(data)
    train_tokens = set(token for text in train.clean_text for token in analyzer(text))
    assert set(vocab) == train_tokens
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, title, frame in zip(axes, ['Raw input', 'Clean training set', 'Clean test set'], [raw, train, test]):
        values = [int((frame.spam == label).sum()) for label in [0, 1]]
        bars = ax.bar(['Ham (0)', 'Spam (1)'], values, color=['#247b92', '#df7943'])
        ax.bar_label(bars, padding=3)
        ax.set_title(title)
        ax.set_ylim(0, max(values)*1.18)
        ax.set_ylabel('Emails')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Class distribution before and after preprocessing', fontsize=15)
    fig.savefig(ROOT / 'reports/class_distribution.png', dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    for label, color, name in [(0, '#247b92', 'Ham'), (1, '#df7943', 'Spam')]:
        lengths = train.loc[train.spam == label, 'clean_text'].map(lambda x: len(analyzer(x)))
        ax.hist(lengths, bins=np.logspace(0, 4, 45), histtype='step', linewidth=2, color=color, label=name)
    ax.set(xscale='log', xlabel='Tokens per email (log scale)', ylabel='Training emails', title='Email length after cleaning — training set only')
    ax.legend()
    fig.savefig(ROOT / 'reports/email_lengths.png', dpi=160)
    plt.close(fig)
    totals = np.asarray(X_train.sum(axis=0)).ravel()
    order = np.argsort(totals)[-15:]
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    ax.barh(vocab[order], totals[order], color='#247b92')
    ax.set(title='Most frequent tokens — training set only', xlabel='Token occurrences')
    fig.savefig(ROOT / 'reports/top_tokens.png', dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()

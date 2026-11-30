from pathlib import Path
import re
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
STOPWORDS = frozenset((ROOT / 'resources/english_stopwords.txt').read_text(encoding='utf-8').splitlines())
PUNCTUATION = str.maketrans('', '', string.punctuation)

def clean_text(text):
    if text is None:
        return ''
    text = re.sub(r'\d+', '', str(text).lower()).translate(PUNCTUATION)
    return ' '.join(word for word in text.split() if word not in STOPWORDS)

def clean_documents(documents):
    return [clean_text(text) for text in documents]

def make_preprocessor():
    return Pipeline([
        ('clean', FunctionTransformer(clean_documents, validate=False)),
        ('counts', CountVectorizer(lowercase=False, token_pattern=r'(?u)\b\w\w+\b',
                                   ngram_range=(1, 1), binary=False, min_df=1, max_df=1.0))
    ])

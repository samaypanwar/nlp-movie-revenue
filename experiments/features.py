"""Training-only transforms matching the original model notebook."""

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


def controls(train, test):
    blocks = []
    for column in ('release_year', 'runtime'):
        pipeline = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
        blocks.append((pipeline.fit_transform(train[[column]]), pipeline.transform(test[[column]])))
    months = np.eye(12)
    blocks.append((months[train.release_month.astype(int) - 1], months[test.release_month.astype(int) - 1]))
    blocks.append((train[['collection_id']].notna().to_numpy(float), test[['collection_id']].notna().to_numpy(float)))
    counts = train.production_companies.explode().value_counts()
    known = set(counts[counts.ge(5)].index)

    def records(frame):
        return [{**{f'genre={g}': 1 for g in row.genres},
                 **{f'company={c if c in known else "rare"}': 1 for c in row.production_companies}}
                for row in frame.itertuples()]
    vectorizer = DictVectorizer()
    blocks.append((vectorizer.fit_transform(records(train)), vectorizer.transform(records(test))))
    return tuple(hstack([csr_matrix(pair[i]) for pair in blocks], format='csr') for i in (0, 1))


def text_features(train, test, max_features=None):
    vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b[^\W\d_]{2,}\b', stop_words='english', min_df=2, max_features=max_features)
    return vectorizer.fit_transform(train.overview), vectorizer.transform(test.overview), vectorizer

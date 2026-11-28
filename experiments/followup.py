"""Focused description-only comparisons using the existing chronological protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from notebooks.corpus import CLEAN_PATH
from .run import FOLDS, paired_summary, split
from .text_only import cohort_from

ALPHAS = [.1, 1, 10, 100, 1000]
EMBEDDING_ALPHAS = [.001, .01, .1, 1, 10, 100, 1000]
QUANTILE_ALPHAS = [.001, .01, .1, 1]
LEXICAL = [('unigram', (1, 1), 'english', False)] + [
    (f'bigram_stop{int(stop)}_sublinear{int(sublinear)}', (1, 2), 'english' if stop else None, sublinear)
    for stop in (True, False) for sublinear in (False, True)
]
STYLE_NAMES = ['log_words', 'log_characters', 'sentences', 'mean_word_length',
               'type_token_ratio', 'punctuation_rate', 'uppercase_rate', 'digit_rate']


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style_features(texts):
    rows = []
    for text in texts:
        words = re.findall(r'\b\w+\b', text)
        characters = max(len(text), 1)
        letters = max(sum(c.isalpha() for c in text), 1)
        rows.append([
            np.log1p(len(words)), np.log1p(len(text)),
            max(len(re.findall(r'[.!?]+', text)), int(bool(text.strip()))),
            np.mean([len(word) for word in words]) if words else 0,
            len({word.casefold() for word in words}) / max(len(words), 1),
            sum(not c.isalnum() and not c.isspace() for c in text) / characters,
            sum(c.isupper() for c in text) / letters,
            sum(c.isdigit() for c in text) / characters,
        ])
    return np.asarray(rows, dtype=float)


def select(folds, candidates, factory):
    records = []
    for config in candidates:
        errors = []
        fold_mae = []
        started = time.monotonic()
        for x, xt, y, yt in folds:
            model = factory(config)
            model.fit(x, y)
            difference = abs(model.predict(xt) - yt)
            errors.extend(difference)
            fold_mae.append(float(difference.mean()))
        records.append(dict(**config, validation_mae=float(np.mean(errors)),
                            fold_mae=fold_mae, seconds=time.monotonic() - started))
    return min(records, key=lambda row: row['validation_mae']), records


def ridge(config):
    return Ridge(alpha=config['alpha'], solver='lsqr', tol=1e-6)


def quantile(config):
    return QuantileRegressor(quantile=.5, alpha=config['alpha'], solver='highs')


def boosted(config):
    return HistGradientBoostingRegressor(
        loss='absolute_error', learning_rate=.05, max_iter=200, early_stopping=False,
        random_state=42, l2_regularization=1, max_leaf_nodes=config['max_leaf_nodes'],
        min_samples_leaf=config['min_samples_leaf'])


def prediction_rows(test, window, name, values):
    actual = np.log(test.revenue.to_numpy(float))
    return [dict(window=window, movie_id=int(movie), release_year=int(year), model=name,
                 actual_log_revenue=float(y), prediction=float(pred), absolute_error=float(abs(pred - y)))
            for movie, year, y, pred in zip(test.movie_id, test.release_year, actual, values)]


def feature_pairs(train, test, inner, features, standardized=False):
    result = []
    for earlier, later in [*inner, (train, test)]:
        x, xt = features(earlier), features(later)
        if standardized:
            scaler = StandardScaler()
            x, xt = scaler.fit_transform(x), scaler.transform(xt)
        result.append((x, xt, np.log(earlier.revenue.to_numpy(float)), np.log(later.revenue.to_numpy(float))))
    return result[:-1], result[-1]


def add_fit(rows, selections, test, window, name, folds, outer, grid, factory):
    started = time.monotonic()
    chosen, candidates = select(folds, grid, factory)
    model = factory(chosen).fit(outer[0], outer[2])
    rows.extend(prediction_rows(test, window, name, model.predict(outer[1])))
    selections.append(dict(window=window, model=name, selected=chosen, candidates=candidates,
                           training_seconds=time.monotonic() - started,
                           solver_iterations=int(np.asarray(model.n_iter_).ravel()[0]) if hasattr(model, 'n_iter_') and model.n_iter_ is not None else None))
    print(f'{window} {name}: {chosen}', flush=True)


def lexical(train, test, inner, rows, selections, window):
    choices = []
    predictions = {}
    for label, ngrams, stop_words, sublinear in LEXICAL:
        folds = []
        for earlier, later in [*inner, (train, test)]:
            vectorizer = TfidfVectorizer(token_pattern=r'(?u)\b[^\W\d_]{2,}\b', min_df=2,
                                         ngram_range=ngrams, stop_words=stop_words, sublinear_tf=sublinear)
            x, xt = vectorizer.fit_transform(earlier.overview), vectorizer.transform(later.overview)
            folds.append((x, xt, np.log(earlier.revenue.to_numpy(float)), np.log(later.revenue.to_numpy(float))))
        outer = folds.pop()
        best, candidates = select(folds, [dict(alpha=a) for a in ALPHAS], ridge)
        pred = ridge(best).fit(outer[0], outer[2]).predict(outer[1])
        predictions[label] = pred
        choices.append(dict(configuration=label, **best))
        selections.append(dict(window=window, model=f'Lexical {label}', selected=best,
                               candidates=candidates, vocabulary=outer[0].shape[1],
                               ngram_range=ngrams, stop_words=stop_words, sublinear_tf=sublinear))
        rows.extend(prediction_rows(test, window, f'Lexical {label}', pred))
        print(f'{window} {label}: alpha={best["alpha"]} validation={best["validation_mae"]:.6f}', flush=True)
    best = min(choices, key=lambda row: row['validation_mae'])
    rows.extend(prediction_rows(test, window, 'Selected lexical', predictions[best['configuration']]))
    selections.append(dict(window=window, model='Selected lexical', selected=best, candidates=choices))


def read_vectors(path, cohort):
    with np.load(path) as cache:
        frame = pd.DataFrame(cache['vectors'], index=cache['movie_ids'])
    if frame.index.has_duplicates or not set(cohort.movie_id).issubset(frame.index):
        raise ValueError('Embedding cache needs one vector for each eligible movie')
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Embedding cache contains nonfinite values')
    return frame


def variant_split(train, test, descriptions):
    keys = descriptions.str.casefold().str.split().str.join(' ')
    keep = ~train.movie_id.map(keys).isin(test.movie_id.map(keys))
    return train.loc[keep], test


def run(args):
    output = Path(args.output) / args.task
    output.mkdir(parents=True, exist_ok=True)
    cohort = cohort_from(pd.read_csv(args.corpus))
    vectors = read_vectors(args.embeddings, cohort) if args.task not in ('lexical', 'style') else None
    manifest = dict(arguments=vars(args), python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__,
                    corpus_sha256=fingerprint(args.corpus), embeddings_sha256=fingerprint(args.embeddings),
                    cohort_films=len(cohort), selection='Pooled earlier-validation MAE; fixed grids before evaluation',
                    scope='Exploratory; existing evaluation windows already inspected',
                    ridge_alphas=ALPHAS, embedding_alphas=EMBEDDING_ALPHAS,
                    quantile_alphas=QUANTILE_ALPHAS, lexical_configurations=LEXICAL,
                    style_features=STYLE_NAMES, fit_threads=1)
    rows, selections, counts = [], [], []
    started = time.monotonic()
    variants = {}
    if args.task == 'ablations':
        transformed = pd.read_csv(Path(args.output) / 'text_variants/descriptions.csv').set_index('movie_id')
        for name in ['person_masked', 'boilerplate_removed', 'both']:
            variants[name] = (read_vectors(Path(args.output) / f'text_variants/{name}.npz', cohort), transformed[name])
        manifest['variant_files'] = {name: fingerprint(Path(args.output) / f'text_variants/{name}.npz') for name in variants}
        manifest['variant_descriptions_sha256'] = fingerprint(Path(args.output) / 'text_variants/descriptions.csv')
    save_json(output / 'manifest.json', manifest)
    for start, end in FOLDS:
        if args.window and start != args.window:
            continue
        window = f'{start}-{end}'
        train, test = split(cohort, start, end)
        inner = [split(train, s, s + 2) for s in (start - 6, start - 3)]
        counts.append(dict(window=window, training=len(train), evaluation=len(test),
                           inner_training=[len(a) for a, b in inner], inner_validation=[len(b) for a, b in inner]))
        if args.task == 'lexical':
            lexical(train, test, inner, rows, selections, window)
        elif args.task == 'style':
            folds, outer = feature_pairs(train, test, inner, lambda frame: style_features(frame.overview), True)
            add_fit(rows, selections, test, window, 'Description style', folds, outer,
                    [dict(alpha=a) for a in ALPHAS], ridge)
        elif args.task in ('median', 'nonlinear'):
            folds, outer = feature_pairs(train, test, inner, lambda frame: vectors.loc[frame.movie_id].to_numpy(),
                                         standardized=args.task == 'median')
            if args.task == 'median':
                add_fit(rows, selections, test, window, 'Standardized embedding ridge', folds, outer,
                        [dict(alpha=a) for a in ALPHAS], ridge)
                add_fit(rows, selections, test, window, 'Embedding median regression', folds, outer,
                        [dict(alpha=a) for a in QUANTILE_ALPHAS], quantile)
            else:
                grid = [dict(max_leaf_nodes=leaves, min_samples_leaf=minimum) for leaves in [7, 15] for minimum in [20, 50]]
                add_fit(rows, selections, test, window, 'Embedding boosted trees', folds, outer, grid, boosted)
        else:
            for name, (variant_vectors, descriptions) in variants.items():
                matched_train, _ = variant_split(train, test, descriptions)
                matched_inner = [variant_split(a, b, descriptions) for a, b in inner]
                counts.append(dict(window=window, variant=name, training=len(matched_train),
                                   original_training=len(train), excluded_after_transform=len(train) - len(matched_train),
                                   inner_excluded=[len(a) - len(c) for (a, b), (c, d) in zip(inner, matched_inner)]))
                folds, outer = feature_pairs(matched_train, test, matched_inner,
                                             lambda frame: variant_vectors.loc[frame.movie_id].to_numpy())
                add_fit(rows, selections, test, window, f'Embedding {name}', folds, outer,
                        [dict(alpha=a) for a in EMBEDDING_ALPHAS], ridge)
                original_folds, original_outer = feature_pairs(matched_train, test, matched_inner,
                                                               lambda frame: vectors.loc[frame.movie_id].to_numpy())
                add_fit(rows, selections, test, window, f'Original embedding matched {name}',
                        original_folds, original_outer, [dict(alpha=a) for a in EMBEDDING_ALPHAS], ridge)
        pd.DataFrame(rows).to_csv(output / 'new_predictions.csv', index=False)
        save_json(output / 'selection.json', selections)
        save_json(output / 'fold_counts.json', counts)
    reference = pd.read_csv(args.reference)
    reference = reference.loc[reference.model.isin(['Training median', 'Embedding', 'TF-IDF'])].copy()
    reference['model'] = reference.model.replace({'Embedding': 'Original embedding ridge', 'TF-IDF': 'Original TF-IDF ridge'})
    frame = pd.DataFrame(rows)
    reference = reference.loc[reference.window.isin(frame.window.unique())]
    for name, group in frame.groupby('model'):
        expected = reference.loc[reference.model.eq('Original embedding ridge')]
        left = group.set_index(['window', 'movie_id']).sort_index()
        right = expected.set_index(['window', 'movie_id']).sort_index()
        if not left.index.equals(right.index) or not np.allclose(left.actual_log_revenue, right.actual_log_revenue, atol=1e-12):
            raise ValueError(f'Prediction alignment failed for {name}')
    combined = pd.concat([reference, frame], ignore_index=True)
    combined.to_csv(output / 'predictions.csv', index=False)
    for ref, filename in [('Training median', 'summary_vs_median.csv'), ('Original embedding ridge', 'summary_vs_embedding.csv')]:
        summary = paired_summary(combined, ref)
        summary.to_csv(output / filename, index=False)
    manifest['elapsed_seconds'] = time.monotonic() - started
    save_json(output / 'manifest.json', manifest)
    print(summary.loc[summary.window.eq('Pooled')].to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['lexical', 'median', 'style', 'ablations', 'nonlinear'], required=True)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--embeddings', default='outputs/minilm_embeddings.npz')
    parser.add_argument('--reference', default='outputs/text_only_ridge/predictions.csv')
    parser.add_argument('--output', default='outputs/followup_2026_11_28')
    parser.add_argument('--window', type=int, choices=[2005, 2009, 2012, 2014])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)

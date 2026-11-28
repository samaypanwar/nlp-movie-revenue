"""Primary question: predict log revenue from descriptions without metadata."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits

from notebooks.corpus import CLEAN_PATH

from .features import text_features
from .ridge_track import RidgeFold, search_ridge, fit_ridge
from .run import FOLDS, split, paired_summary
from .cssnmf import MetadataCSSNMF


def cohort_from(movies, matched=False):
    frame = movies.loc[movies.revenue.gt(0) & movies.release_year.notna()].copy()
    if matched:
        companies = frame.production_companies.fillna('[]').map(json.loads)
        frame = frame.loc[companies.map(bool) & frame.revenue_cpi_2016.notna()].copy()
    frame['normalized_plot'] = frame.overview.str.casefold()
    return frame


def prepare(train, test):
    x, xt, vocabulary = text_features(train, test)
    return dict(train=train, test=test, x=x, xt=xt, vocabulary=vocabulary,
                y=np.log(train.revenue.to_numpy(float)), yt=np.log(test.revenue.to_numpy(float)))


def select_nmf(inner, alphas, ranks):
    candidates = []
    for rank in ranks:
        folds = []
        for data in inner:
            model = NMF(n_components=rank, init='nndsvda', random_state=42, max_iter=700)
            w, wt = model.fit_transform(data['x']), model.transform(data['xt'])
            folds.append(RidgeFold(w, wt, data['y'], data['yt']))
        selection = search_ridge(folds, alphas=alphas)
        candidates.append(dict(topics=rank, **asdict(selection)))
    return min(candidates, key=lambda c: c['mean_mae']), candidates


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    movies = pd.read_csv(args.corpus)
    cohort = cohort_from(movies, args.matched)
    embedding = None
    if args.embeddings:
        cache = np.load(args.embeddings)
        embedding = pd.DataFrame(cache['vectors'], index=cache['movie_ids'])
    manifest = dict(arguments=vars(args), cohort_films=len(cohort), python=platform.python_version(),
                    corpus_sha256=hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest(),
                    prediction_features='Overview text only; no metadata covariates',
                    cssnmf='Paper objective: nonnegative factors, L1 topic rows, signed unpenalized regression; projected solver rather than paper ANLS',
                    validation='Two expanding three-year windows preceding each outer evaluation start',
                    scope='Exploratory chronological evaluation; existing windows previously inspected')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    predictions, selections, diagnostics, counts = [], [], [], []
    for start, end in FOLDS:
        if args.window and start != args.window:
            continue
        train, test = split(cohort, start, end)
        data = prepare(train, test)
        inner = [prepare(*split(train, s, s + 2)) for s in (start - 6, start - 3)]
        window = f'{start}-{end}'
        counts.append(dict(window=window, training=len(train), evaluation=len(test), vocabulary=data['x'].shape[1]))
        print(f'{window} train={len(train)} test={len(test)}', flush=True)

        def save(name, pred):
            for movie, year, actual, value in zip(test.movie_id, test.release_year, data['yt'], pred):
                predictions.append(dict(window=window, movie_id=int(movie), release_year=int(year), model=name,
                                        actual_log_revenue=actual, prediction=float(value), absolute_error=float(abs(value - actual))))
        save('Training median', np.full(len(test), np.median(data['y'])))
        if args.track == 'ridge':
            for kind in ['TF-IDF'] + (['Embedding'] if embedding is not None else []):
                folds = []
                for b in inner:
                    x, xt = b['x'], b['xt']
                    if kind == 'Embedding':
                        x, xt = embedding.loc[b['train'].movie_id].to_numpy(), embedding.loc[b['test'].movie_id].to_numpy()
                    folds.append(RidgeFold(x, xt, b['y'], b['yt']))
                selection = search_ridge(folds, alphas=args.alphas)
                x, xt = data['x'], data['xt']
                if kind == 'Embedding':
                    x, xt = embedding.loc[train.movie_id].to_numpy(), embedding.loc[test.movie_id].to_numpy()
                model = fit_ridge(x, data['y'], alpha=selection.alpha)
                save(kind, model.predict(xt))
                selections.append(dict(window=window, model=kind, **asdict(selection)))
                print(f'  {kind} alpha={selection.alpha} validation={selection.mean_mae:.4f}', flush=True)
            chosen, candidates = select_nmf(inner, args.alphas, args.topics)
            model = NMF(n_components=chosen['topics'], init='nndsvda', random_state=42, max_iter=700)
            w, wt = model.fit_transform(data['x']), model.transform(data['xt'])
            prediction = fit_ridge(w, data['y'], alpha=chosen['alpha']).predict(wt)
            save('Unsupervised NMF ridge', prediction)
            selections.append(dict(window=window, model='Unsupervised NMF ridge', selected=chosen, candidates=candidates))
        else:
            candidates = []
            for rank in args.topics:
                for weight in args.supervision:
                    errors = []
                    for b in inner:
                        model = MetadataCSSNMF(n_components=rank, supervision_weight=weight, alpha=0,
                                               max_iter=args.max_iter, tol=args.tol, inference_max_iter=2000)
                        model.fit(b['x'], csr_matrix((len(b['train']), 0)), b['y'])
                        pred = model.predict(b['xt'], csr_matrix((len(b['test']), 0)))
                        errors.extend(abs(pred - b['yt']))
                    candidates.append(dict(topics=rank, supervision_weight=weight, validation_mae=float(np.mean(errors))))
                    print(f'  k={rank} lambda={weight} validation={np.mean(errors):.4f}', flush=True)
            for name, eligible in [('NMF unpenalized', [c for c in candidates if c['supervision_weight'] == 0]),
                                   ('CSSNMF positive lambda', [c for c in candidates if c['supervision_weight'] > 0]),
                                   ('CSSNMF including zero', candidates)]:
                chosen = min(eligible, key=lambda c: c['validation_mae'])
                model = MetadataCSSNMF(n_components=chosen['topics'], supervision_weight=chosen['supervision_weight'],
                                       alpha=0, max_iter=args.max_iter, tol=args.tol, inference_max_iter=2000)
                model.fit(data['x'], csr_matrix((len(train), 0)), data['y'])
                save(name, model.predict(data['xt'], csr_matrix((len(test), 0))))
                selections.append(dict(window=window, model=name, selected=chosen, candidates=candidates))
                diagnostics.append(dict(window=window, model=name, converged=bool(model.convergence_), n_iter=model.n_iter_,
                                        inference_converged=bool(model.last_inference_converged_),
                                        objective_history=model.objective_history_,
                                        top_words=[[data['vocabulary'].get_feature_names_out()[j] for j in row.argsort()[-10:][::-1]] for row in model.components_]))
        frame = pd.DataFrame(predictions)
        frame.to_csv(output / 'predictions.csv', index=False)
        paired_summary(frame, 'Training median').to_csv(output / 'summary.csv', index=False)
        (output / 'selection.json').write_text(json.dumps(selections, indent=2), encoding='utf-8')
        (output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
        pd.DataFrame(counts).to_csv(output / 'fold_counts.csv', index=False)
    print(paired_summary(pd.DataFrame(predictions), 'Training median').to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', choices=['ridge', 'cssnmf'], required=True)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--embeddings', help='Optional cached MiniLM embeddings (.npz)')
    parser.add_argument('--output', required=True)
    parser.add_argument('--matched', action='store_true')
    parser.add_argument('--window', type=int, choices=[2005, 2009, 2012, 2014])
    parser.add_argument('--alphas', nargs='+', type=float, default=[.001, .01, .1, 1, 10, 100, 1000])
    parser.add_argument('--topics', nargs='+', type=int, default=[5, 10, 20])
    parser.add_argument('--supervision', nargs='+', type=float, default=[0, .0001, .001, .01, .1, 1])
    parser.add_argument('--max-iter', type=int, default=300)
    parser.add_argument('--tol', type=float, default=1e-7)
    args = parser.parse_args()
    if args.track == 'cssnmf' and (0 not in args.supervision or not any(x > 0 for x in args.supervision)):
        parser.error('Include zero and positive supervision weights')
    with threadpool_limits(limits=1):
        run(args)

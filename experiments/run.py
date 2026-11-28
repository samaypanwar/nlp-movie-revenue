"""Run matched chronological experiments. See experiments/README.md."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits

from .features import controls, text_features
from .ridge_track import RidgeFold, search_ridge, fit_ridge

FOLDS = [(2005, 2008), (2009, 2011), (2012, 2013), (2014, 2016)]


def split(frame, start, end):
    test = frame.loc[frame.release_year.between(start, end)]
    train = frame.loc[frame.release_year.lt(start) & ~frame.normalized_plot.isin(test.normalized_plot)]
    return train, test


def prepare(train, test, max_features):
    c, ct = controls(train, test)
    x, xt, vectorizer = text_features(train, test, max_features)
    return dict(train=train, test=test, c=c, ct=ct, x=x, xt=xt, vectorizer=vectorizer,
                y=np.log(train.revenue.to_numpy(float)), yt=np.log(test.revenue.to_numpy(float)))


def paired_summary(predictions, reference='Tuned controls'):
    rows = []
    for window, group in [('Pooled', predictions), *list(predictions.groupby('window', sort=False))]:
        pivot = group.pivot(index=['movie_id', 'release_year'], columns='model', values='absolute_error')
        if reference not in pivot or pivot.isna().any().any():
            raise ValueError('Every model must have an error for every evaluation film')
        baseline = pivot[reference]
        for model in pivot:
            delta = (pivot[model] - baseline).to_numpy()
            rng = np.random.default_rng(42)
            sums = np.zeros(2000)
            years = pivot.index.get_level_values('release_year').to_numpy()
            for year in np.unique(years):
                values = delta[years == year]
                sums += values[rng.integers(len(values), size=(2000, len(values)))].sum(axis=1)
            lower, upper = np.quantile(sums / len(delta), [.025, .975])
            rows.append(dict(window=window, model=model, reference=reference, films=len(delta), mae=pivot[model].mean(),
                             delta_mae=delta.mean(), lower_95=lower, upper_95=upper))
    return pd.DataFrame(rows)


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    movies = pd.read_csv(args.corpus)
    for field in ['genres', 'production_companies']:
        movies[field] = movies[field].fillna('[]').map(json.loads)
    cohort = movies.loc[movies.revenue.notna() & movies.release_year.notna()
                        & movies.revenue_cpi_2016.notna() & movies.production_companies.map(bool)].copy()
    cohort['normalized_plot'] = cohort.overview.str.casefold()
    predictions, selections, diagnostics = [], [], []
    embeddings = None
    if args.embeddings:
        cache = np.load(args.embeddings)
        embeddings = pd.DataFrame(cache['vectors'], index=cache['movie_ids'])
    manifest = dict(arguments=vars(args), python=platform.python_version(), sklearn=sklearn.__version__,
                    corpus_sha256=hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest(),
                    validation='Two three-year expanding windows immediately before each outer window',
                    scope='Recorded revenue primary target; no new holdout; final window previously inspected')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for start, end in FOLDS:
        if args.window and start != args.window:
            continue
        window = f'{start}-{end}'
        train, test = split(cohort, start, end)
        outer = prepare(train, test, args.max_features)
        inner = []
        for validation_start in (start - 6, start - 3):
            tr, va = split(train, validation_start, validation_start + 2)
            if len(tr) < 100 or len(va) < 30:
                raise ValueError('Insufficient chronological validation support')
            inner.append(prepare(tr, va, args.max_features))
        print(f'{window}: train={len(train)} evaluation={len(test)}; inner={[len(b["test"]) for b in inner]}', flush=True)

        def ridge_folds(kind):
            result = []
            for b in inner:
                p, pt = None, None
                if kind == 'TF-IDF':
                    p, pt = b['x'], b['xt']
                elif kind == 'NMF':
                    nmf = NMF(n_components=5, init='nndsvda', random_state=42, max_iter=500)
                    p, pt = nmf.fit_transform(b['x']), nmf.transform(b['xt'])
                elif kind == 'embedding':
                    p = embeddings.loc[b['train'].movie_id].to_numpy()
                    pt = embeddings.loc[b['test'].movie_id].to_numpy()
                result.append(RidgeFold(b['c'], b['ct'], b['y'], b['yt'], p, pt))
            return result

        def save_prediction(name, pred):
            for movie, year, actual, value in zip(test.movie_id, test.release_year, outer['yt'], pred):
                predictions.append(dict(window=window, movie_id=int(movie), release_year=int(year), model=name,
                                        actual_log_revenue=actual, prediction=value, absolute_error=abs(value - actual)))
        baseline_selection = search_ridge(ridge_folds('controls'), alphas=args.alphas)
        base = fit_ridge(outer['c'], outer['y'], alpha=baseline_selection.alpha)
        save_prediction('Tuned controls', base.predict(outer['ct']))
        selections.append(dict(window=window, model='Tuned controls', **asdict(baseline_selection)))
        fixed = fit_ridge(outer['c'], outer['y'], alpha=1)
        save_prediction('Fixed controls alpha 1', fixed.predict(outer['ct']))
        if args.track == 'ridge':
            for kind in ['TF-IDF', 'NMF'] + (['embedding'] if embeddings is not None else []):
                selection = search_ridge(ridge_folds(kind), alphas=args.alphas, plot_weights=args.plot_weights)
                p, pt = outer['x'], outer['xt']
                if kind == 'NMF':
                    nmf = NMF(n_components=5, init='nndsvda', random_state=42, max_iter=500)
                    p, pt = nmf.fit_transform(outer['x']), nmf.transform(outer['xt'])
                elif kind == 'embedding':
                    p, pt = embeddings.loc[train.movie_id].to_numpy(), embeddings.loc[test.movie_id].to_numpy()
                model = fit_ridge(outer['c'], outer['y'], alpha=selection.alpha, plot=p, plot_weight=selection.plot_weight)
                save_prediction(f'Tuned {kind}', model.predict(outer['ct'], pt))
                fixed = fit_ridge(outer['c'], outer['y'], alpha=1, plot=p)
                save_prediction(f'Fixed {kind} alpha 1', fixed.predict(outer['ct'], pt))
                selections.append(dict(window=window, model=f'Tuned {kind}', **asdict(selection)))
                print(f'  {kind}: alpha={selection.alpha} weight={selection.plot_weight} validation MAE={selection.mean_mae:.4f}', flush=True)
        else:
            from .cssnmf import MetadataCSSNMF
            candidates = []
            for k in args.topics:
                for weight in args.supervision:
                    errors = []
                    for b in inner:
                        model = MetadataCSSNMF(n_components=k, supervision_weight=weight,
                                               alpha=baseline_selection.alpha, max_iter=args.max_iter, random_state=42)
                        model.fit(b['x'], b['c'], b['y'])
                        errors.extend(abs(model.predict(b['xt'], b['ct']) - b['yt']))
                    row = dict(topics=k, supervision_weight=weight, validation_mae=float(np.mean(errors)))
                    candidates.append(row)
                    print(f'  topics={k} supervision={weight} validation MAE={row["validation_mae"]:.4f}', flush=True)
            # Select unsupervised and supervised models separately, so supervised gain is identifiable.
            for name, eligible in [('Unsupervised NMF matched', [r for r in candidates if r['supervision_weight'] == 0]),
                                   ('CSSNMF', [r for r in candidates if r['supervision_weight'] > 0])]:
                best = min(eligible, key=lambda r: r['validation_mae'])
                model = MetadataCSSNMF(n_components=best['topics'], supervision_weight=best['supervision_weight'],
                                       alpha=baseline_selection.alpha, max_iter=args.max_iter, random_state=42)
                model.fit(outer['x'], outer['c'], outer['y'])
                save_prediction(name, model.predict(outer['xt'], outer['ct']))
                selections.append(dict(window=window, model=name, alpha=baseline_selection.alpha, selected=best, candidates=candidates))
                diagnostics.append(dict(window=window, model=name, n_iter=model.n_iter_, converged=bool(model.convergence_),
                                        objective_history=model.objective_history_,
                                        top_words=[[outer['vectorizer'].get_feature_names_out()[j] for j in row.argsort()[-10:][::-1]] for row in model.components_]))
        frame = pd.DataFrame(predictions)
        frame.to_csv(output / 'predictions.csv', index=False)
        paired_summary(frame).to_csv(output / 'summary.csv', index=False)
        if args.track == 'cssnmf':
            paired_summary(frame, 'Unsupervised NMF matched').to_csv(output / 'summary_vs_unsupervised.csv', index=False)
        (output / 'selection.json').write_text(json.dumps(selections, indent=2), encoding='utf-8')
        (output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    print(paired_summary(pd.DataFrame(predictions)).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--track', choices=['ridge', 'cssnmf'], required=True)
    parser.add_argument('--corpus', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--embeddings')
    parser.add_argument('--window', type=int, choices=[2005, 2009, 2012, 2014])
    parser.add_argument('--max-features', type=int, default=None)
    parser.add_argument('--alphas', type=float, nargs='+', default=[.01, .1, 1, 10, 100, 1000])
    parser.add_argument('--plot-weights', type=float, nargs='+', default=[.1, 1, 10])
    parser.add_argument('--topics', type=int, nargs='+', default=[5, 10])
    parser.add_argument('--supervision', type=float, nargs='+', default=[0, .1, 1])
    parser.add_argument('--max-iter', type=int, default=100)
    args = parser.parse_args()
    if args.track == 'cssnmf' and (0 not in args.supervision or not any(x > 0 for x in args.supervision)):
        parser.error('CSSNMF needs zero supervision and at least one positive supervision weight')
    with threadpool_limits(limits=1):
        run(args)

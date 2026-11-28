"""Chronological ANLS CSSNMF selection and interpretation artifacts."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from notebooks.corpus import CLEAN_PATH

from .cssnmf_anls import ANLSCSSNMF
from .text_only import cohort_from, prepare
from .run import FOLDS, split, paired_summary


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def fit_checked(data, k, weight, seed=42, tol=1e-6, max_seconds=90):
    model = ANLSCSSNMF(n_components=k, supervision_weight=weight, random_state=seed, max_iter=3000, tol=tol, max_seconds=max_seconds)
    start = time.monotonic()
    model.fit(data['x'], data['y'])
    pred = model.predict(data['xt'])
    return model, pred, dict(converged=bool(model.converged_), iterations=model.n_iter_,
                             objective=model.objective_history_[-1], seconds=time.monotonic() - start,
                             inference_kkt=model.inference_kkt_,
                             max_block_kkt=max(max(d['w_kkt'], d['h_kkt']) for d in model.block_diagnostics_))


def run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    movies = pd.read_csv(args.corpus)
    cohort = cohort_from(movies)
    start, end = next(f for f in FOLDS if f[0] == args.window)
    train, test = split(cohort, start, end)
    outer = prepare(train, test)
    inner = [prepare(*split(train, s, s + 2)) for s in (start - 6, start - 3)]
    manifest = dict(arguments=vars(args), training=len(train), evaluation=len(test),
                    solver='Alternating NNLS, unpenalized least squares, paper normalization',
                    initialization='NMF nndsvdar seed-specific warm start, max1000 tol1e-5; differs from paper random uniform',
                    selection='Pooled earlier validation film MAE; converged fits only; seed42; lambda zero competes',
                    stopping='Three successive relative objective changes <=1e-6, min10 max3000; NNLS KKT audit <=1e-7; 90 second per-fit limit for resumed hard configurations; earlier completed audited fits retained',
                    features='Full-vocabulary training-only TF-IDF; overview only')
    save_json(output / 'manifest.json', manifest)
    candidates = []
    cache = output / 'validation_candidates.json'
    if cache.exists():
        candidates = json.loads(cache.read_text())
    for k in args.topics:
        for weight in args.supervision:
            if any(c['topics'] == k and c['lambda'] == weight for c in candidates):
                continue
            errors = []
            checks = []
            failure = None
            for b in inner:
                try:
                    model, pred, check = fit_checked(b, k, weight)
                    errors.extend(abs(pred - b['yt']))
                    checks.append(check)
                except (RuntimeError, np.linalg.LinAlgError) as exc:
                    failure = str(exc)
                    break
            eligible = failure is None and all(c['converged'] for c in checks)
            row = dict(topics=k, **{'lambda': weight}, validation_mae=float(np.mean(errors)) if errors else None,
                       eligible=eligible, checks=checks, failure=failure)
            candidates.append(row)
            save_json(cache, candidates)
            print(f'{start} k{k} lambda{weight:g}: validation={row["validation_mae"]} eligible={eligible}', flush=True)
    eligible = [c for c in candidates if c['eligible']]
    choices = {
        'ANLS NMF': min([c for c in eligible if c['lambda'] == 0], key=lambda c: c['validation_mae']),
        'ANLS CSSNMF': min(eligible, key=lambda c: c['validation_mae']),
        'ANLS positive CSSNMF': min([c for c in eligible if c['lambda'] > 0], key=lambda c: c['validation_mae'])}
    save_json(output / 'selected.json', choices)
    predictions = []
    topic_rows = []
    diagnostics = []
    seed_rows = []
    topic_cache = {}
    median = np.median(outer['y'])
    for movie, year, actual in zip(test.movie_id, test.release_year, outer['yt']):
        predictions.append(dict(window=f'{start}-{end}', movie_id=int(movie), release_year=int(year), model='Training median',
                                actual_log_revenue=actual, prediction=median, absolute_error=abs(median - actual)))
    # Reuse identical selected fits across the three comparison labels.
    for label, choice in choices.items():
        key = (choice['topics'], choice['lambda'])
        if key not in topic_cache:
            model, pred, check = fit_checked(outer, *key, max_seconds=600)
            topic_cache[key] = (model, pred, check)
        model, pred, check = topic_cache[key]
        for movie, year, actual, value in zip(test.movie_id, test.release_year, outer['yt'], pred):
            predictions.append(dict(window=f'{start}-{end}', movie_id=int(movie), release_year=int(year), model=label,
                                    actual_log_revenue=actual, prediction=value, absolute_error=abs(value - actual)))
        diagnostics.append(dict(model=label, **check, selected=choice, objective_history=model.objective_history_,
                                final_blocks=model.block_diagnostics_[-1]))
        if label != 'ANLS CSSNMF':
            continue
        # Target-free weights establish support and representative examples.
        train_weights = model.transform(outer['x'])
        test_weights = model.transform(outer['xt'])
        topic_scale = train_weights.std(axis=0)
        terms = outer['vocabulary'].get_feature_names_out()
        for topic, h in enumerate(model.components_):
            unit = h / np.linalg.norm(h)
            similarity = np.asarray(outer['x'] @ unit).ravel()
            representatives = np.argsort(similarity)[-3:][::-1]
            topic_rows.append(dict(window=f'{start}-{end}', topic=topic + 1, topics=len(model.components_),
                                   selected_lambda=choice['lambda'], top_words=', '.join(terms[h.argsort()[-15:][::-1]]),
                                   coefficient=float(model.topic_coef_[topic]),
                                   contribution_per_training_sd=float(model.topic_coef_[topic] * topic_scale[topic]),
                                   training_nonzero=int((train_weights[:, topic] > 1e-8).sum()),
                                   test_nonzero=int((test_weights[:, topic] > 1e-8).sum()),
                                   representative_ids=', '.join(str(int(train.iloc[i].movie_id)) for i in representatives)))
        np.savez_compressed(output / 'selected_model.npz', components=model.components_, topic_coef=model.topic_coef_,
                            intercept=model.intercept_, terms=terms, train_movie_ids=train.movie_id.to_numpy(),
                            train_weights=train_weights, test_movie_ids=test.movie_id.to_numpy(), test_weights=test_weights)
        # Hold chosen rank and lambda fixed: seed and stricter-tolerance diagnostics.
        reference = model.components_ / np.linalg.norm(model.components_, axis=1)[:, None]
        for seed, tol in [(42, 1e-7), (17, 1e-6), (23, 1e-6)]:
            try:
                alternate, alternative_pred, alternative_check = fit_checked(outer, *key, seed=seed, tol=tol, max_seconds=600)
            except (RuntimeError, np.linalg.LinAlgError) as exc:
                seed_rows.append(dict(window=f'{start}-{end}', seed=seed, tol=tol, converged=False, failure=str(exc),
                                      mae=None, mean_prediction_change=None, topic_cosine_min=None,
                                      topic_cosine_mean=None, top10_overlap_mean=None))
                continue
            units = alternate.components_ / np.linalg.norm(alternate.components_, axis=1)[:, None]
            rows, columns = linear_sum_assignment(reference @ units.T, maximize=True)
            cosine = (reference @ units.T)[rows, columns]
            overlaps = [len(set(model.components_[i].argsort()[-10:]) & set(alternate.components_[j].argsort()[-10:])) for i, j in zip(rows, columns)]
            seed_rows.append(dict(window=f'{start}-{end}', seed=seed, tol=tol, **alternative_check,
                                  mae=float(np.mean(abs(alternative_pred - outer['yt']))),
                                  mean_prediction_change=float(np.mean(abs(alternative_pred - pred))),
                                  topic_cosine_min=float(cosine.min()), topic_cosine_mean=float(cosine.mean()),
                                  top10_overlap_mean=float(np.mean(overlaps))))
        pd.DataFrame(seed_rows).to_csv(output / 'robustness.csv', index=False)
    frame = pd.DataFrame(predictions)
    frame.to_csv(output / 'predictions.csv', index=False)
    paired_summary(frame, 'Training median').to_csv(output / 'summary.csv', index=False)
    pd.DataFrame(topic_rows).to_csv(output / 'topics.csv', index=False)
    save_json(output / 'diagnostics.json', diagnostics)
    print(paired_summary(frame, 'Training median').to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--window', type=int, choices=[2005, 2009, 2012, 2014], required=True)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--output', required=True)
    parser.add_argument('--topics', nargs='+', type=int, default=[5, 10, 20])
    parser.add_argument('--supervision', nargs='+', type=float, default=[0, .0001, .001, .01, .1, 1])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args)

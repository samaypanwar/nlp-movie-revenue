"""Fixed selected weak-supervision configurations: tolerance robustness check.

No parameter selection occurs here. Refit each saved selected configuration at
the original and tightened solver settings, keeping chronological folds fixed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cssnmf import MetadataCSSNMF
from .run import prepare, split


def run():
    selection_path = Path('outputs/cssnmf_weak/selection.json')
    arguments = json.loads((selection_path.parent / 'manifest.json').read_text())['arguments']
    movies = pd.read_csv(arguments['corpus'])
    for column in ['genres', 'production_companies']:
        movies[column] = movies[column].fillna('[]').map(json.loads)
    cohort = movies.loc[movies.revenue.notna() & movies.release_year.notna()
                        & movies.revenue_cpi_2016.notna()
                        & movies.production_companies.map(bool)].copy()
    cohort['normalized_plot'] = cohort.overview.str.casefold()
    rows = []
    for selected in json.loads(selection_path.read_text()):
        if selected['model'] != 'CSSNMF':
            continue
        start, end = map(int, selected['window'].split('-'))
        train, test = split(cohort, start, end)
        data = prepare(train, test, arguments['max_features'])
        config = selected['selected']
        row = dict(fold=selected['window'], topics=config['topics'],
                   supervision_weight=config['supervision_weight'], alpha=selected['alpha'])
        for label, tol, max_iter in [('default', 1e-4, arguments['max_iter']),
                                     ('tightened', 1e-8, 300)]:
            model = MetadataCSSNMF(n_components=config['topics'],
                                   supervision_weight=config['supervision_weight'],
                                   alpha=selected['alpha'], tol=tol, max_iter=max_iter,
                                   random_state=42)
            model.fit(data['x'], data['c'], data['y'])
            prediction = model.predict(data['xt'], data['ct'])
            row.update({f'{label}_mae': float(np.mean(abs(prediction - data['yt']))),
                        f'{label}_n_iter': model.n_iter_,
                        f'{label}_objective_converged': model.convergence_,
                        f'{label}_objective': model.objective_history_[-1],
                        f'{label}_final_gain': model.objective_history_[-2] - model.objective_history_[-1],
                        f'{label}_inference_converged': model.last_inference_converged_,
                        f'{label}_inference_n_iter': model.last_inference_n_iter_,
                        f'{label}_inference_relative_step': model.last_inference_relative_step_})
            supervised = (model.intercept_ + data['c'] @ model.metadata_coef_
                          + model.training_weights_ @ model.topic_coef_)
            inferred = model.predict(data['x'], data['c'])
            row[f'{label}_training_prediction_gap'] = float(np.mean(abs(supervised - inferred)))
            row[f'{label}_training_supervised_mae'] = float(np.mean(abs(supervised - data['y'])))
            row[f'{label}_training_inferred_mae'] = float(np.mean(abs(inferred - data['y'])))
            print(selected['window'], label, {k: v for k, v in row.items() if k.startswith(label)}, flush=True)
        row['mae_change_tightened_minus_default'] = row['tightened_mae'] - row['default_mae']
        rows.append(row)
        pd.DataFrame(rows).to_csv('outputs/cssnmf_tolerance_check.csv', index=False)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()

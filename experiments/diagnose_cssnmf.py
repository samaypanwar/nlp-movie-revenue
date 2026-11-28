"""Refit previously selected models to measure supervised/inferred weight gaps.

Run from the repository root, for example::

    python -m experiments.diagnose_cssnmf --selections \
        outputs/cssnmf_initial/selection.json outputs/cssnmf_weak/selection.json

This diagnostic never selects hyperparameters. Training-only supervised weights
are used solely to describe the optimization/inference mismatch, not as forecasts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .cssnmf import MetadataCSSNMF
from .run import prepare, split


def diagnose(selection_paths, output):
    rows = []
    for selection_path in selection_paths:
        selection_path = Path(selection_path)
        manifest = json.loads((selection_path.parent / 'manifest.json').read_text(encoding='utf-8'))
        arguments = manifest['arguments']
        movies = pd.read_csv(arguments['corpus'])
        for column in ['genres', 'production_companies']:
            movies[column] = movies[column].fillna('[]').map(json.loads)
        cohort = movies.loc[movies.revenue.notna() & movies.release_year.notna()
                            & movies.revenue_cpi_2016.notna()
                            & movies.production_companies.map(bool)].copy()
        cohort['normalized_plot'] = cohort.overview.str.casefold()
        selections = json.loads(selection_path.read_text(encoding='utf-8'))
        for selection in selections:
            if selection['model'] != 'CSSNMF':
                continue
            start, end = map(int, selection['window'].split('-'))
            train, test = split(cohort, start, end)
            data = prepare(train, test, arguments['max_features'])
            chosen = selection['selected']
            model = MetadataCSSNMF(
                n_components=chosen['topics'], supervision_weight=chosen['supervision_weight'],
                alpha=selection['alpha'], max_iter=arguments['max_iter'], random_state=42)
            model.fit(data['x'], data['c'], data['y'])
            supervised_prediction = (model.intercept_ + data['c'] @ model.metadata_coef_
                                     + model.training_weights_ @ model.topic_coef_)
            inferred_prediction = model.predict(data['x'], data['c'])
            row = dict(
                source=str(selection_path), fold=selection['window'],
                supervision_weight=model.supervision_weight, topics=model.n_components,
                alpha=model.alpha, training_films=len(train), text_features=data['x'].shape[1],
                training_supervised_weights_mae=float(np.mean(abs(supervised_prediction - data['y']))),
                training_text_inferred_mae=float(np.mean(abs(inferred_prediction - data['y']))),
                mean_absolute_prediction_difference=float(np.mean(abs(supervised_prediction - inferred_prediction))),
                objective_converged=bool(model.convergence_), n_iter=model.n_iter_,
                final_objective=model.objective_history_[-1],
                final_objective_improvement=model.objective_history_[-2] - model.objective_history_[-1],
                training_inference_converged=bool(model.last_inference_converged_),
                training_inference_iterations=model.last_inference_n_iter_,
                training_inference_relative_step=model.last_inference_relative_step_)
            evaluation_prediction = model.predict(data['xt'], data['ct'])
            row.update(evaluation_mae=float(np.mean(abs(evaluation_prediction - data['yt']))),
                       evaluation_inference_converged=bool(model.last_inference_converged_),
                       evaluation_inference_iterations=model.last_inference_n_iter_)
            rows.append(row)
            print(row, flush=True)
            # Preserve completed evidence if a later refit is interrupted.
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output_path, index=False)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selections', nargs='+', default=['outputs/cssnmf_initial/selection.json'])
    parser.add_argument('--output', default='outputs/cssnmf_training_inference_gap.csv')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        diagnose(args.selections, args.output)

"""Observed embedding errors and local word-deletion sensitivity, not causal attribution."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


from notebooks.corpus import CLEAN_PATH, RAW_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/embedding_interpretation')
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--raw', default=str(RAW_PATH))
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv('outputs/text_only_ridge/predictions.csv')
    pivot = predictions.pivot(index=['window', 'movie_id', 'release_year'], columns='model', values='absolute_error')
    frame = pivot.reset_index()
    frame['embedding_minus_baseline'] = frame.Embedding - frame['Training median']
    movies = pd.read_csv(args.corpus)
    raw = pd.read_csv(args.raw, low_memory=False)
    raw['movie_id'] = pd.to_numeric(raw.id, errors='coerce')
    titles = raw.dropna(subset=['movie_id']).drop_duplicates('movie_id').set_index('movie_id').title
    frame = frame.merge(movies[['movie_id', 'overview', 'revenue']], on='movie_id', validate='one_to_one')
    frame['title'] = frame.movie_id.map(titles)
    frame['very_small_recorded_revenue'] = frame.revenue.le(10000)
    embedding_pred = predictions.loc[predictions.model.eq('Embedding'), ['movie_id', 'prediction', 'actual_log_revenue']]
    frame = frame.merge(embedding_pred, on='movie_id', validate='one_to_one')
    frame['signed_log_error'] = frame.prediction - frame.actual_log_revenue
    frame['direction'] = np.where(frame.signed_log_error > 0, 'overprediction', 'underprediction')
    frame.to_csv(output / 'all_film_errors.csv', index=False)
    selected = []
    for window, group in frame.groupby('window'):
        for name, examples in [('Helped', group.nsmallest(3, 'embedding_minus_baseline')),
                               ('Hurt', group.nlargest(3, 'embedding_minus_baseline'))]:
            examples = examples.copy()
            examples['selection'] = name
            selected.append(examples)
    examples = pd.concat(selected, ignore_index=True)
    examples.to_csv(output / 'extreme_examples.csv', index=False)
    # Add supported revenue-bin views to expose whether a few unusual labels drive the result.
    frame['revenue_bin'] = pd.cut(frame.revenue, [0, 1e4, 1e6, 1e7, 1e8, np.inf], include_lowest=True).astype(str)
    grouped = frame.groupby('revenue_bin').agg(films=('movie_id', 'size'), baseline_mae=('Training median', 'mean'),
                                               embedding_mae=('Embedding', 'mean'), delta=('embedding_minus_baseline', 'mean'))
    grouped.to_csv(output / 'revenue_bin_errors.csv')
    # Representative rather than extreme: four films closest to the overall median delta.
    median_delta = frame.embedding_minus_baseline.median()
    typical = frame.loc[(frame.embedding_minus_baseline - median_delta).abs().nsmallest(4).index]
    typical.to_csv(output / 'typical_examples.csv', index=False)
    print(examples[['window', 'selection', 'title', 'revenue', 'Training median', 'Embedding', 'embedding_minus_baseline', 'direction']].to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

"""Descriptive text-defined and revenue-label sensitivity slices."""

from pathlib import Path
import pandas as pd
from .run import paired_summary


def main():
    output = Path('outputs/embedding_interpretation')
    films = pd.read_csv(output / 'all_film_errors.csv')
    predictions = pd.read_csv(output / 'predictions_with_constants.csv')
    patterns = {
        'documentary': r'\bdocumentar(?:y|ies)\b',
        'war': r'\bwar\b', 'crime': r'\bcrime\b', 'love': r'\blove\b',
        'family': r'\bfamily\b', 'teen': r'\bteen(?:s|ager|agers)?\b'}
    records = []
    slices = {name: films.overview.str.contains(pattern, case=False, regex=True) for name, pattern in patterns.items()}
    slices['recorded revenue above 10000'] = films.revenue.gt(10000)
    for name, mask in slices.items():
        ids = set(films.loc[mask, 'movie_id'])
        if len(ids) < 30:
            continue
        selected = predictions.loc[predictions.movie_id.isin(ids)]
        summary = paired_summary(selected, 'Training median')
        row = summary.loc[summary.window.eq('Pooled') & summary.model.eq('Embedding')].iloc[0].to_dict()
        row.update(slice=name, median_recorded_revenue=float(films.loc[mask, 'revenue'].median()))
        records.append(row)
    pd.DataFrame(records).to_csv(output / 'text_and_label_slices.csv', index=False)
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == '__main__':
    main()

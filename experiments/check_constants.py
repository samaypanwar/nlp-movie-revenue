"""Stronger non-text baselines; all choices use earlier validation only."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from notebooks.corpus import CLEAN_PATH

from .text_only import cohort_from
from .run import FOLDS, split, paired_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    args = parser.parse_args()
    cohort = cohort_from(pd.read_csv(args.corpus))
    source = pd.read_csv('outputs/text_only_ridge/predictions.csv')
    records = []
    selections = []
    for start, end in FOLDS:
        train, test = split(cohort, start, end)
        candidates = []
        for q in np.arange(.1, .901, .05):
            errors = []
            for s in (start - 6, start - 3):
                earlier, validation = split(train, s, s + 2)
                errors.extend(abs(np.log(validation.revenue) - np.quantile(np.log(earlier.revenue), q)))
            candidates.append(dict(quantile=float(q), mae=float(np.mean(errors))))
        selected = min(candidates, key=lambda c: c['mae'])
        selections.append(dict(window=f'{start}-{end}', selected=selected, candidates=candidates))
        constants = {'Training mean': np.log(train.revenue).mean(),
                     'Validated constant': np.quantile(np.log(train.revenue), selected['quantile'])}
        for name, value in constants.items():
            for movie, year, actual in zip(test.movie_id, test.release_year, np.log(test.revenue)):
                records.append(dict(window=f'{start}-{end}', movie_id=int(movie), release_year=int(year), model=name,
                                    actual_log_revenue=actual, prediction=value, absolute_error=abs(value - actual)))
    output = Path('outputs/embedding_interpretation')
    output.mkdir(exist_ok=True, parents=True)
    frame = pd.concat([source, pd.DataFrame(records)], ignore_index=True)
    frame.to_csv(output / 'predictions_with_constants.csv', index=False)
    (output / 'constant_selection.json').write_text(json.dumps(selections, indent=2), encoding='utf-8')
    summary = paired_summary(frame, 'Validated constant')
    summary.to_csv(output / 'summary_vs_validated_constant.csv', index=False)
    print(summary.loc[summary.window.eq('Pooled')].to_string(index=False))


if __name__ == '__main__':
    main()

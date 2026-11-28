"""Merge independently executed description-only CSSNMF windows."""

import argparse
import json
from pathlib import Path
import pandas as pd
from .run import paired_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    sources = [Path(p) for p in args.sources]
    predictions = pd.concat([pd.read_csv(p / 'predictions.csv') for p in sources], ignore_index=True)
    keys = ['window', 'model', 'movie_id']
    duplicates = predictions.loc[predictions.duplicated(keys, keep=False)]
    if len(duplicates) and (duplicates.groupby(keys).prediction.agg(lambda s: s.max() - s.min()) > 1e-8).any():
        raise ValueError('Duplicate fold outputs disagree')
    predictions = predictions.drop_duplicates(keys).sort_values(['window', 'model', 'movie_id'])
    counts = pd.concat([pd.read_csv(p / 'fold_counts.csv') for p in sources]).drop_duplicates('window')
    if counts.window.nunique() != 4 or counts.evaluation.sum() != 2806:
        raise ValueError('Expected all four primary windows and 2806 films')
    lists = {}
    for filename in ['selection.json', 'diagnostics.json']:
        records = {}
        for p in sources:
            for row in json.loads((p / filename).read_text()):
                records.setdefault((row['window'], row['model']), row)
        lists[filename] = list(records.values())
    manifest = json.loads((sources[0] / 'manifest.json').read_text())
    manifest['merged_sources'] = args.sources
    manifest['arguments']['window'] = None
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination / 'predictions.csv', index=False)
    counts.to_csv(destination / 'fold_counts.csv', index=False)
    paired_summary(predictions, 'Training median').to_csv(destination / 'summary.csv', index=False)
    for filename, records in lists.items():
        (destination / filename).write_text(json.dumps(records, indent=2), encoding='utf-8')
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Assemble the fixed-grid description-only follow-up comparisons."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run import paired_summary

MAIN_MODELS = ['Training median', 'Original TF-IDF ridge', 'Original embedding ridge',
               'Selected lexical', 'Standardized embedding ridge', 'Embedding median regression',
               'Description style', 'Embedding person_masked', 'Embedding boilerplate_removed',
               'Embedding both', 'Embedding boosted trees']


def merge_predictions(root):
    sources = [pd.read_csv(root / task / 'predictions.csv') for task in ['lexical', 'median', 'style', 'ablations', 'nonlinear']]
    frame = pd.concat(sources, ignore_index=True)
    keys = ['window', 'movie_id', 'model']
    duplicates = frame.loc[frame.duplicated(keys, keep=False)]
    if (duplicates.groupby(keys).prediction.agg(lambda values: values.max() - values.min()) > 1e-10).any():
        raise ValueError('Repeated reference predictions disagree across tasks')
    frame = frame.drop_duplicates(keys)
    if not np.isfinite(frame[['prediction', 'actual_log_revenue', 'absolute_error']].to_numpy()).all():
        raise ValueError('Nonfinite prediction or error')
    expected = frame.loc[frame.model.eq('Training median')].set_index(['window', 'movie_id']).sort_index()
    for model, group in frame.groupby('model'):
        candidate = group.set_index(['window', 'movie_id']).sort_index()
        if not candidate.index.equals(expected.index) or len(candidate) != 2806 or group.window.nunique() != 4:
            raise ValueError(f'Incomplete evaluation coverage for {model}')
        if not np.allclose(candidate.actual_log_revenue, expected.actual_log_revenue, atol=1e-12):
            raise ValueError(f'Actual revenue differs for {model}')
        if not np.allclose(abs(candidate.prediction - candidate.actual_log_revenue), candidate.absolute_error, atol=1e-12):
            raise ValueError(f'Incorrect saved error for {model}')
    return frame


def interval(row):
    return f'[{row.lower_95:+.4f}, {row.upper_95:+.4f}]'


def main(args):
    root = Path(args.output)
    reports = Path('reports')
    reports.mkdir(exist_ok=True)
    frame = merge_predictions(root)
    frame.to_csv(root / 'combined_predictions.csv', index=False)
    summary = paired_summary(frame, 'Original embedding ridge')
    summary.to_csv(root / 'summary_vs_embedding.csv', index=False)
    median = paired_summary(frame, 'Training median')
    median.to_csv(root / 'summary_vs_median.csv', index=False)
    pooled = summary.loc[summary.window.eq('Pooled')].set_index('model')
    main = pooled.loc[MAIN_MODELS]
    best = main.drop('Training median').mae.idxmin()
    median_result = median.loc[median.window.eq('Pooled') & median.model.eq('Embedding median regression')].iloc[0]
    baseline_mae = pooled.loc['Training median', 'mae']
    lines = ['# Movie description follow-up experiments', '', 'Executed November 28, 2026.', '',
             '## Findings', '',
             f'The lowest pooled log MAE among the prespecified comparisons is {pooled.loc[best, "mae"]:.6f} for {best}. '
             'Model settings were selected with earlier validation films, not these evaluation scores. '
             'Ranking methods by their pooled evaluation result is descriptive and does not provide an untouched estimate for a newly selected winner.', '',
             f'Median regression reduces log MAE by {(baseline_mae - median_result.mae) / baseline_mae:.2%} against '
             f'the constant training median, a paired change of {median_result.delta_mae:+.6f} with interval {interval(median_result)}. '
             'It also improves on both the original embedding ridge and the standardized ridge comparator. '
             'This supports retaining median regression as a useful description-only benchmark under the tested protocol.', '',
             'The selected lexical procedure scores slightly better than the old unigram baseline, but that paired interval includes zero. '
             'It remains worse than the original embedding ridge. The style baseline does not improve on the constant baseline. '
             'None of the name/boilerplate perturbations has a clear pooled effect against its matched original-text comparator. '
             'Boosted trees do not establish a pooled gain over original ridge in their paired interval. '
             'These results favor a better regression head on the existing embeddings over expanding the topic-model search at this point.', '',
             'Every model below predicts the same 2,806 films across 2005–2008, 2009–2011, 2012–2013, and 2014–2016. '
             'The cohort contains 6,348 films with positive recorded revenue and valid dates; no company or CPI coverage is required. '
             'Predictors use descriptions only. Dates define training and validation membership.', '',
             '## Main comparison', '',
             'Changes are relative to the original frozen MiniLM embedding ridge. Negative changes favor the comparison. '
             'Intervals use 2,000 paired film bootstraps within release year, conditional on fitted models and observed years.', '',
             '| Model | Log MAE | Change vs original embedding | 95% paired interval |',
             '|---|---:|---:|---|']
    for name, row in main.iterrows():
        lines.append(f'| {name} | {row.mae:.6f} | {row.delta_mae:+.6f} | {interval(row)} |')
    lines += ['', '## Lexical baseline', '',
              'The fixed search includes the original alphabetic unigram TF-IDF configuration and four unigram/bigram '
              'configurations crossing English stop-word removal with linear or sublinear term frequency. All use min_df=2, '
              'L2 normalization, no vocabulary cap, and ridge alpha 0.1, 1, 10, 100, 1000. '
              'Representation and alpha are selected jointly using pooled earlier-validation MAE.', '',
              'The reference unigram predictions reproduce the saved original TF-IDF predictions. '
              'The per-configuration scores below describe fixed configurations; the Selected lexical row above is the actual validation-selected procedure.', '',
              '| Configuration | Log MAE | Change vs original embedding | 95% paired interval |', '|---|---:|---:|---|']
    for name, row in pooled.loc[pooled.index.str.startswith('Lexical ')].iterrows():
        lines.append(f'| {name} | {row.mae:.6f} | {row.delta_mae:+.6f} | {interval(row)} |')
    lexical = frame.loc[frame.model.isin(['Selected lexical', 'Original TF-IDF ridge'])]
    comparison = paired_summary(lexical, 'Original TF-IDF ridge')
    row = comparison.loc[comparison.window.eq('Pooled') & comparison.model.eq('Selected lexical')].iloc[0]
    lines += ['', f'The validation-selected lexical procedure changes MAE against the old unigram model by {row.delta_mae:+.6f}, '
              f'with interval {interval(row)}.', '',
              '## Regression loss and scaling', '',
              'Median regression uses QuantileRegressor at quantile 0.5, HiGHS, and L1 alpha 0.001, 0.01, 0.1, 1. '
              'Each embedding dimension is standardized on its own training films. '
              'A standardized ridge comparator searches alpha 0.1, 1, 10, 100, 1000. '
              'The original embedding ridge uses unstandardized unit-normalized vectors. '
              'Median regression changes both the loss and the penalty family; any difference cannot be attributed solely to MAE alignment.', '']
    comparison = paired_summary(frame.loc[frame.model.isin(['Embedding median regression', 'Standardized embedding ridge'])],
                                'Standardized embedding ridge')
    row = comparison.loc[comparison.window.eq('Pooled') & comparison.model.eq('Embedding median regression')].iloc[0]
    lines += [f'Median regression changes MAE relative to standardized ridge by {row.delta_mae:+.6f}, with interval {interval(row)}.', '',
              'Standardized ridge selects alpha 1000 in every window, the upper grid boundary. '
              'Median regression selects alpha 0.01 in the first two windows and 0.001 in the last two, the lower grid boundary. '
              'These are results for the stated grids, not evidence that either model is fully tuned.', '',
              '## What the text signal uses', '',
              'The writing-style baseline uses log word and character counts, sentence count, average word length, '
              'type-token ratio, punctuation rate, uppercase rate, and digit rate. It uses training-only standardization '
              'and the same five-alpha ridge grid as the lexical experiment.', '',
              'Person masking uses the fixed NLTK English multiclass maximum-entropy entity recognizer with '
              'the English averaged-perceptron POS tagger, Punkt sentence boundaries, and Treebank word spans. '
              'Only PERSON spans are replaced with `someone`. The resource versions and archive hashes are recorded locally. '
              'The recognizer is not trained or tuned using movie revenue.', '',
              'Boilerplate removal drops whole sentences matching `directed by`, `produced by`, `starring`, '
              '`documentary`/`documentaries`, or `based on`, case-insensitively. The combination removes those same original '
              'sentences and masks persons in retained sentences. Empty results become `[description removed]`.', '']
    preparation = json.loads((root / 'text_variants/preparation_manifest.json').read_text(encoding='utf-8'))
    encoding = json.loads((root / 'text_variants/encoding_manifest.json').read_text(encoding='utf-8'))
    lines += [f'NLTK version: {preparation["nltk"]}. Encoder: {encoding["encoder"]}, revision `{encoding["revision"]}`. '
              f'Reencoding 16 original descriptions, including the four longest, differs from the saved cache by at most '
              f'{encoding["source_cache_check_max_difference"]:.3g} per coordinate. '
              'Unchanged descriptions reuse the original cache; changed descriptions use the same token-window pooling and normalization.', '',
              '| Variant | Changed descriptions | Empty-description fallbacks |', '|---|---:|---:|']
    for name, details in encoding['variants'].items():
        lines.append(f'| {name} | {details["changed"]} | {details["fallback"]} |')
    lines += ['', 'Every transformed model searches ridge alpha 0.001, 0.01, 0.1, 1, 10, 100, 1000. '
              'Training excludes original overview duplicates and exact transformed-text duplicates of the validation/evaluation set. '
              'For each variant, a separately tuned original-embedding comparator uses exactly the same permitted training rows. '
              'The following comparisons therefore control for training membership:', '',
              '| Variant | Original-text matched MAE | Transformed-text MAE | Change | 95% paired interval |',
              '|---|---:|---:|---:|---|']
    for name in ['person_masked', 'boilerplate_removed', 'both']:
        ref = f'Original embedding matched {name}'
        target = f'Embedding {name}'
        comparison = paired_summary(frame.loc[frame.model.isin([ref, target])], ref)
        row = comparison.loc[comparison.window.eq('Pooled') & comparison.model.eq(target)].iloc[0]
        lines.append(f'| {name} | {pooled.loc[ref, "mae"]:.6f} | {row.mae:.6f} | {row.delta_mae:+.6f} | {interval(row)} |')
    counts = json.loads((root / 'ablations/fold_counts.json').read_text(encoding='utf-8'))
    lines += ['', '| Window | Variant | Extra outer training exclusions | Extra inner training exclusions |', '|---|---|---:|---|']
    for row in counts:
        if 'variant' in row:
            lines.append(f'| {row["window"]} | {row["variant"]} | {row["excluded_after_transform"]} | {row["inner_excluded"]} |')
    audit_path = root / 'text_variants/person_audit.csv'
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        lines += ['', '### Person-recognition quality check', '',
                  'A fixed-seed sample of 50 detected spans was manually reviewed from text context, without revenue labels. '
                  f'The annotations are {audit.assessment.value_counts().to_dict()}. '
                  'This checks detected-span precision qualitatively; it does not measure missed names or establish general NER accuracy. '
                  'False positives in this sample include Meet, Air Force, Pompe disease, and Mother Nature. '
                  'Some correct person detections cover only part of a full name, leaving identifying tokens behind. '
                  'The person_or_named_character label includes fictional and nonhuman named characters; it is not a measure of human-person accuracy. '
                  'The sample and notes are saved with the local outputs.']
    lines += ['', 'Masking changes referential information and may damage narrative meaning. '
              'The recognizer also makes mistakes. Removing a whole sentence can remove actual plot information and documentary identity. '
              'These perturbations cannot establish memorization, causal effects, or a clean separation of story content from nuisance cues.', '',
              '## Nonlinear embedding head', '',
              'HistGradientBoostingRegressor uses absolute_error loss, learning_rate=0.05, max_iter=200, '
              'l2_regularization=1, random_state=42, and early_stopping=False. '
              'The four candidates cross max_leaf_nodes 7/15 with min_samples_leaf 20/50. '
              'There is no random internal validation split. Embedding coordinates are not interpreted as linguistic features.', '',
              '## Performance by release window', '',
              '| Window | Model | Films | Log MAE | Change vs original embedding | 95% paired interval |',
              '|---|---|---:|---:|---:|---|']
    for row in summary.loc[~summary.window.eq('Pooled') & summary.model.isin(MAIN_MODELS[3:])].itertuples():
        lines.append(f'| {row.window} | {row.model} | {row.films} | {row.mae:.6f} | {row.delta_mae:+.6f} | {interval(row)} |')
    lines += ['', '## Selected settings', '', '| Task | Window | Model | Selected settings | Validation MAE |',
              '|---|---|---|---|---:|']
    for task in ['lexical', 'median', 'style', 'ablations', 'nonlinear']:
        for row in json.loads((root / task / 'selection.json').read_text(encoding='utf-8')):
            if task == 'lexical' and row['model'] != 'Selected lexical':
                continue
            selected = row['selected']
            settings = {key: value for key, value in selected.items() if key not in ['validation_mae', 'fold_mae', 'seconds']}
            lines.append(f'| {task} | {row["window"]} | {row["model"]} | {settings} | {selected["validation_mae"]:.6f} |')
    lines += ['', '## Runtime and reproducibility', '', '| Task | Elapsed seconds |', '|---|---:|']
    for task in ['lexical', 'median', 'style', 'ablations', 'nonlinear']:
        manifest = json.loads((root / task / 'manifest.json').read_text(encoding='utf-8'))
        lines.append(f'| {task} | {manifest["elapsed_seconds"]:.1f} |')
    lines += ['', 'Elapsed times include validation and final fits and summary generation; tasks may overlap in wall time. '
              'Regression fits use one thread; encoding uses two CPU threads. '
              'Manifests record library versions, corpus/cache hashes, all candidates, selected settings, and model iterations. '
              'NER preparation and encoding have separate provenance manifests.', '',
              'A Windows physical-core detection warning during boosted-tree fitting fell back to counting logical cores; '
              'the one-thread fit limit remained in place. All specified candidates and outer fits completed.', '',
              'The original release windows were already inspected. These experiments were specified before their new evaluation scores '
              'were examined, but they remain exploratory on reused evaluation films. The grids are small; boundary selections are '
              'reported without expanding them using outer-test feedback. Paired intervals do not account for model selection, multiple '
              'comparisons, franchise dependence, uncertain revenue provenance, or pretrained-model exposure to historical films. '
              'No claim of accurate prospective box-office forecasting follows from a small MAE improvement.', '',
              '## Files and commands', '',
              'Run commands are in [experiments/README.md](../experiments/README.md). '
              'The new output root is `outputs/followup_2026_11_28/`; per-film outputs and model caches are ignored by Git. '
              'Local task prompts remain ignored and are not part of the repository contents.', '']
    figures = reports / 'figures'
    figures.mkdir(exist_ok=True)
    plotted = main.drop(['Training median', 'Original embedding ridge', 'Original TF-IDF ridge']).sort_values('delta_mae')
    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    positions = np.arange(len(plotted))
    ax.hlines(positions, plotted.lower_95, plotted.upper_95, color='#245778')
    ax.scatter(plotted.delta_mae, positions, color='#245778', s=25, zorder=3)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    display_names = {'Embedding person_masked': 'Person names masked',
                     'Embedding boilerplate_removed': 'Boilerplate removed',
                     'Embedding both': 'Names and boilerplate removed'}
    ax.set(yticks=positions, yticklabels=[display_names.get(name, name) for name in plotted.index],
           xlabel='Change in log MAE versus original embedding ridge', title='Description-only follow-up: 2,806 later releases')
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(figures / 'followup_comparison.png', dpi=220)
    plt.close(fig)
    lines[lines.index('## Main comparison'):lines.index('## Main comparison')] = [
        '![Paired follow-up comparisons](figures/followup_comparison.png)', '']
    report = reports / 'Movie_Revenue_Followup_2026_11_28.md'
    report.write_text('\n'.join(lines), encoding='utf-8')
    print(main.sort_values('mae').to_string(), flush=True)
    print(f'Saved {report}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/followup_2026_11_28')
    main(parser.parse_args())

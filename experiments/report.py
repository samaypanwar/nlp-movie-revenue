"""Build the experiment note from saved predictions and selection records."""

import json
from pathlib import Path
import pandas as pd
from .run import paired_summary


def main():
    reports = Path('reports')
    reports.mkdir(exist_ok=True)
    root = Path('outputs')
    ridge = pd.read_csv(root / 'ridge_with_embeddings/predictions.csv')
    initial = pd.read_csv(root / 'cssnmf_initial/predictions.csv')
    weak = pd.read_csv(root / 'cssnmf_weak/predictions.csv')
    tables = []
    for data, label in [(ridge, 'Ridge tuning'), (initial, 'CSSNMF initial grid'), (weak, 'CSSNMF weak supervision')]:
        result = paired_summary(data)
        result['experiment'] = label
        tables.append(result)
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(root / 'combined_summary.csv', index=False)
    rows = summary.loc[summary.window.eq('Pooled')]
    lines = [
        '# Tuned Ridge and CSSNMF Movie Revenue Experiments',
        '', 'Run date November 11, 2026', '',
        'These experiments address the secondary question of incremental value beyond metadata. The primary question of whether descriptions alone predict revenue is addressed in [Movie Description Only Results](Movie_Description_Only_Results.md).', '',
        '## Main findings', '',
        'Tuning improves the metadata-only baseline from 1.665395 to 1.651346 pooled log MAE. Tuned embeddings achieve 1.651339, effectively the same result; their paired change is -0.000007 with interval [-0.011826, 0.012397]. Tuned TF-IDF and NMF also provide no clear pooled improvement. The implemented CSSNMF variant performs worse, with much larger losses under stronger supervision.', '',
        'These are executed local experiments on the repository cohort, rather than copied results from the original report. Hyperparameters are selected using earlier-year validation, and every comparison uses the same 2,660 outer evaluation films.', '',
        '## Pooled results', '',
        'Lower log MAE is better. Changes and paired 95% intervals below use tuned metadata controls as the reference. Duplicate controls rows are omitted.', '',
        '| Experiment | Model | Log MAE | Change | 95% interval |',
        '|---|---|---:|---:|---|']
    for row in rows.itertuples():
        if row.experiment != 'Ridge tuning' and row.model in ['Tuned controls', 'Fixed controls alpha 1']:
            continue
        lines.append(f'| {row.experiment} | {row.model} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    lines += ['', 'The improvement from tuning controls alone is -0.014049 log MAE, with paired interval [-0.028234, -0.002066]. Tuning therefore matters to the baseline, while the tuned plot additions do not establish incremental pooled value.', '',
              '### Embedding performance by release window', '',
              '| Window | Tuned controls MAE | Tuned embedding MAE | Change | 95% paired interval |',
              '|---|---:|---:|---:|---|']
    ridge_summary = tables[0]
    for row in ridge_summary.loc[~ridge_summary.window.eq('Pooled') & ridge_summary.model.eq('Tuned embedding')].itertuples():
        base = ridge_summary.loc[ridge_summary.window.eq(row.window) & ridge_summary.model.eq('Tuned controls'), 'mae'].iloc[0]
        lines.append(f'| {row.window} | {base:.6f} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    lines += ['', '## Ridge selections', '',
              'Each cell shows ridge alpha and plot-block weight. The metadata-only model tunes alpha independently. Text weights change the relative penalty on plot features.', '',
              '| Window | Model | Alpha | Plot weight | Validation MAE |', '|---|---|---:|---:|---:|']
    selected = json.loads((root / 'ridge_with_embeddings/selection.json').read_text())
    for row in selected:
        lines.append(f'| {row["window"]} | {row["model"]} | {row["alpha"]:g} | {row["plot_weight"]:g} | {row["mean_mae"]:.6f} |')
    lines += ['', 'The searched alphas are 0.01, 0.1, 1, 10, 100, and 1000; plot weights are 0.1, 1, and 10. A selected weight of 0.1 is at the lower grid boundary, so the text-weight search is not exhaustive. Shrinking a plot block can make a combined model nearly identical to controls alone; that is not evidence of a useful text contribution.', '',
              '## CSSNMF comparison', '',
              'The implementation jointly learns nonnegative topics and a signed revenue regression including metadata. Topic dictionary rows have unit L1 norm. Its objective is:', '',
              '    [ ||X-WH||²_F + lambda (||y-b-C beta-W theta||² + alpha ||[beta,theta]||²) ] / n', '',
              'This is a proposed metadata-aware, regularized variant of the [published CSSNMF formulation](https://www.mdpi.com/1999-4893/16/4/187). It uses TF-IDF, projected gradient updates with backtracking, and ridge regression. It is not a reproduction of the published solver. New-film topic weights are inferred from text without revenue labels.', '',
              'Both topic experiments select between 5 and 10 topics. The initial grid compares lambda 0, 0.1, and 1. The weaker-supervision follow-up compares 0, 0.0001, 0.001, and 0.01. Each experiment selects its unsupervised model from lambda zero and supervised model from positive weights separately. The regression alpha is inherited from tuned controls and held the same for both, rather than independently tuned for CSSNMF. Seed is 42.', '',
              '| Grid | Window | Selected topics | Selected positive lambda | Validation MAE |',
              '|---|---|---:|---:|---:|']
    for folder, label in [('cssnmf_initial', 'Initial'), ('cssnmf_weak', 'Weak')]:
        for row in json.loads((root / folder / 'selection.json').read_text()):
            if row['model'] == 'CSSNMF':
                s = row['selected']
                lines.append(f'| {label} | {row["window"]} | {s["topics"]} | {s["supervision_weight"]:g} | {s["validation_mae"]:.6f} |')
    contrast = paired_summary(weak, 'Unsupervised NMF matched')
    c = contrast.loc[contrast.window.eq('Pooled') & contrast.model.eq('CSSNMF')].iloc[0]
    lines += ['', f'In the weak grid, supervised CSSNMF changes pooled MAE relative to its matched unsupervised comparator by {c.delta_mae:+.6f}, with paired interval [{c.lower_95:+.6f}, {c.upper_95:+.6f}]. This directly tests supervised topic learning within the implemented variant.', '',
              'The stronger-supervision grid performs substantially worse out of sample. A diagnostic checks the difference between predictions using supervised training weights and predictions using topic weights inferred from the same training text. A large gap means label-guided training weights cannot be reproduced by text inference; lower training error therefore need not translate to new films.', '']
    gap_path = root / 'cssnmf_training_inference_gap.csv'
    if gap_path.exists():
        lines += ['The saved diagnostic is `outputs/cssnmf_training_inference_gap.csv`. The initial-grid fits show:', '',
                  '| Window | Training MAE with supervised weights | Training MAE with text-inferred weights | Mean prediction gap |',
                  '|---|---:|---:|---:|']
        gap = pd.read_csv(gap_path)
        for row in gap.loc[gap.source.str.contains('cssnmf_initial')].itertuples():
            lines.append(f'| {row.fold} | {row.training_supervised_weights_mae:.4f} | {row.training_text_inferred_mae:.4f} | {row.mean_absolute_prediction_difference:.4f} |')
        lines += ['', 'All four selected initial-grid models satisfy the implemented objective and inference stopping criteria. The gap is therefore not explained by an obvious failure to run text inference to its stopping tolerance. These criteria establish numerical stopping, not global optimality.', '']
    tolerance_path = root / 'cssnmf_tolerance_check.csv'
    if tolerance_path.exists():
        lines += ['### Optimization tolerance check', '',
                  'All selected weak-supervision fits initially stopped after one outer optimization iteration at tolerance 1e-4. To check that this was not masking a useful improvement, the same selected configurations were refitted at tolerance 1e-8 with up to 300 optimization iterations and 300 inference iterations. This check keeps hyperparameters fixed and does not repeat model selection.', '',
                  '| Window | Default MAE | Tighter optimization MAE | Change | Tight iterations |',
                  '|---|---:|---:|---:|---:|']
        for row in pd.read_csv(tolerance_path).itertuples():
            lines.append(f'| {row.fold} | {row.default_mae:.6f} | {row.tightened_mae:.6f} | {row.mae_change_tightened_minus_default:+.6f} | {row.tightened_n_iter} |')
        lines += ['', 'All four tighter fits and their text inference meet the implemented stopping criteria. Error increases slightly in each window. This fixed-configuration check does not reveal a gain hidden by early stopping, but it is not a replacement for a full hyperparameter search at tighter tolerance.', '']
    lines += ['## Evaluation and verification', '',
              'Outer windows are 2005–2008, 2009–2011, 2012–2013, and 2014–2016, with 806, 678, 461, and 715 films. Inner validation uses the two three-year windows immediately preceding each outer start. All transforms are fitted only on the corresponding earlier training films. Training excludes exact normalized overview matches to validation or test overviews.', '',
              'The raw movie and CPI inputs match both checksums recorded by the repository. Rebuilding reproduces 32,105 cleaned overviews and 6,348 films with positive revenue and known dates. The frozen encoder uses all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, with the original tokenizer-window pooling.', '',
              'Tests cover ridge selection and prediction, chronological and duplicate exclusions, train-only preprocessing, paired row alignment, CSSNMF objective calculation and descent, topic constraints, label-free inference, zero-supervision dictionary independence, and agreement of inference with independent nonnegative least squares.', '',
              '## Limits and next decisions', '',
              'The results remain exploratory. The last window was already inspected in the original project, and the weak-supervision grid was introduced after diagnosing the first grid. Bootstrap intervals condition on observed years and fitted models, and do not incorporate model selection or repeated experimentation. They are not confirmation on a new holdout.', '',
              'CSSNMF uses one seed, a small topic-count grid, and a fixed inherited regression penalty. Initial NMF fits can hit their 100-iteration limit, and some supervised optimization fits can also reach their limit. Saved objective histories and convergence diagnostics should be checked before treating this as an optimized CSSNMF benchmark. A negative result here applies to the tested implementation and settings, not every supervised topic model.', '',
              'Local core experiments use Python 3.11.9 and the recorded installed scientific libraries rather than the original Python 3.14 Poetry environment. The fixed baseline is close to the reported original value but is not bit-for-bit identical; all new comparisons are internally matched in this local environment. Solver tolerance is explicitly 1e-6.', '',
              'Before expanding the model search, the useful next decisions are whether to prioritize predictive accuracy with a nonlinear head, or revise CSSNMF to reduce the supervised-weight versus inferred-weight mismatch. Joint tuning of CSSNMF regularization, additional seeds, and stronger convergence checks would be needed for a broader comparison.', '',
              '## Files and reproduction', '',
              'Run instructions and the exact objective are in [experiments/README.md](../experiments/README.md). Each result directory preserves a manifest, every candidate validation score, per-film predictions, paired summaries, and topic diagnostics. Core and encoder environment inventories are saved under `outputs/`.', '',
              '- `outputs/ridge_with_embeddings/` contains the complete ridge comparison.',
              '- `outputs/cssnmf_initial/` contains the first supervised topic grid.',
              '- `outputs/cssnmf_weak/` contains the weaker-supervision follow-up.',
              '- `outputs/combined_summary.csv` collects all window and pooled results.', '',
              'Per-film outputs and model caches are ignored by Git; this report records the results.', '']
    (reports / 'Movie_Revenue_Next_Experiments.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()

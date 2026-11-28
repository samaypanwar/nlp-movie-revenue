"""Generate a results note for the primary description-only question."""

import json
from pathlib import Path
import pandas as pd
from .run import paired_summary


def main():
    reports = Path('reports')
    reports.mkdir(exist_ok=True)
    root = Path('outputs')
    ridge = pd.read_csv(root / 'text_only_ridge/predictions.csv')
    css = pd.read_csv(root / 'text_only_cssnmf/predictions.csv')
    # Baseline is identical; retain only one copy in the combined paired table.
    merged = pd.concat([ridge, css.loc[~css.model.eq('Training median')]], ignore_index=True)
    summary = paired_summary(merged, 'Training median')
    summary.to_csv(root / 'text_only_combined_summary.csv', index=False)
    pooled = summary.loc[summary.window.eq('Pooled')]
    base = pooled.loc[pooled.model.eq('Training median'), 'mae'].iloc[0]
    embedding = pooled.loc[pooled.model.eq('Embedding')].iloc[0]
    lines = ['# Movie Description Only Revenue Prediction', '', 'Executed November 11, 2026', '',
             'The later [Predictive Patterns analysis](Movie_Text_Predictive_Patterns.md) contains the numerically audited ANLS CSSNMF comparison and topic and embedding interpretation. CSSNMF scores below retain the earlier provisional solver results.', '',
             '## Answer to the primary question', '',
             f'Movie descriptions do contain usable predictive information in this experiment. Frozen sentence embeddings with tuned ridge regression reduce pooled log MAE from {base:.6f} for a constant baseline to {embedding.mae:.6f}, a {(base-embedding.mae)/base:.2%} reduction. Their paired change is {embedding.delta_mae:+.6f}, with 95% interval [{embedding.lower_95:+.6f}, {embedding.upper_95:+.6f}]. This is a modest predictive improvement, not evidence of accurate revenue forecasts or a causal effect of narrative content.', '',
             'No release year, month, genre, runtime, company, franchise, or budget enters any predictor. Release dates are used solely to construct chronological training, validation, and evaluation sets.', '',
             '## Pooled results', '',
             'All models below predict the same 2,806 evaluation films. Lower log MAE is better. Differences and 95% paired intervals use the training-median baseline.', '',
             'CSSNMF also improves on the constant baseline in the recorded fits, but its selected supervised fits reach the 300-iteration limit. Treat those scores as provisional, not a converged or exact algorithmic reproduction of the paper. Embeddings provide the clearest completed result here.', '',
             '| Model | Log MAE | Change | 95% paired interval |', '|---|---:|---:|---|']
    for row in pooled.itertuples():
        lines.append(f'| {row.model} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    contrast = paired_summary(css, 'NMF unpenalized')
    contrast.to_csv(root / 'text_only_cssnmf/summary_vs_unsupervised.csv', index=False)
    comparison = contrast.loc[contrast.window.eq('Pooled') & contrast.model.eq('CSSNMF including zero')].iloc[0]
    lines += ['', f'Allowing supervised topic learning changes pooled MAE relative to its same-solver unpenalized unsupervised comparator by {comparison.delta_mae:+.6f}, with paired interval [{comparison.lower_95:+.6f}, {comparison.upper_95:+.6f}]. Numerical stopping limitations for these topic fits are listed below.']
    lines += ['', 'The baseline predicts the median training log revenue for every film in an evaluation window. It uses no description or movie attributes. Median is appropriate for the absolute-error scoring criterion. All learned models fit only on earlier films.', '',
              'TF-IDF and unsupervised NMF ridge show smaller pooled improvements whose intervals cross zero. This does not prove that words or topics lack signal; it means these fitted models do not clearly outperform the constant baseline in the pooled comparison.', '',
              '## Embedding performance by evaluation window', '',
              '| Window | Films | Constant MAE | Embedding MAE | Change | 95% interval |',
              '|---|---:|---:|---:|---:|---|']
    for row in summary.loc[~summary.window.eq('Pooled') & summary.model.eq('Embedding')].itertuples():
        median = summary.loc[summary.window.eq(row.window) & summary.model.eq('Training median'), 'mae'].iloc[0]
        lines.append(f'| {row.window} | {row.films} | {median:.6f} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    lines += ['', 'The first window has no clear embedding advantage; the other three show lower error with paired intervals below zero. Intervals are pointwise and exploratory.', '',
              '## Data and validation', '',
              'The primary cohort contains all 6,348 cleaned English-original-language films with usable overviews, positive recorded revenue, and valid release dates. Company availability and CPI coverage are not eligibility requirements. The four outer windows contain 868, 729, 481, and 728 evaluation films, totaling 2,806. Earlier releases supply training data.', '',
              'For each outer start, inner validation uses the two preceding three-year release windows. Every TF-IDF vocabulary and NMF fit is learned on its inner training films only. Training films with exact normalized overview matches to validation or evaluation plots are excluded. Frozen embeddings use the existing pinned all-MiniLM-L6-v2 checkpoint and token-window pooling; no revenue fine-tuning is performed.', '',
              'Text-only ridge searches alpha in 0.001, 0.01, 0.1, 1, 10, 100, and 1000. Unsupervised NMF ridge searches 5, 10, and 20 topics jointly with alpha. Model selection minimizes pooled validation-film log MAE. A separate plot-block weight is unnecessary with no metadata block, since a uniform feature multiplier would duplicate ridge penalty tuning.', '',
              '## CSSNMF specification and lambda selection', '',
              'This run removes metadata and the added regression-coefficient penalty. Its objective is the paper CSSNMF objective, up to division by the number of training films:', '',
              '    [ ||X-WH||_F^2 + lambda ||y-b-W theta||^2 ] / n', '',
              'W and H are nonnegative; each topic row of H sums to one; the intercept and regression coefficients are unconstrained. X is TF-IDF and y is natural log recorded revenue. At lambda zero, topics are learned without labels and unpenalized regression is then fitted to their weights. Test weights are always inferred from text alone with the dictionary fixed.', '',
              'The objective and constraints follow [Lindstrom et al. 2023](https://www.mdpi.com/1999-4893/16/4/187), but the numerical solver uses projected block-gradient updates with backtracking rather than the paper alternating nonnegative least-squares algorithm. These results are therefore not an exact algorithmic reproduction of the paper.', '',
              'The grid combines topic counts 5, 10, 20 with lambda 0, 0.0001, 0.001, 0.01, 0.1, 1. Each combination is evaluated on the same two earlier-year validation windows using target-free inference and log MAE. Unlike the previous metadata experiment, zero competes directly with positive values in the model labeled CSSNMF including zero. CSSNMF positive lambda selects only positive weights; NMF unpenalized selects only zero. These additional labels expose the effect of excluding or allowing zero.', '',
              '| Window | Model | Selected topics | Selected lambda | Validation MAE |',
              '|---|---|---:|---:|---:|']
    selected = json.loads((root / 'text_only_cssnmf/selection.json').read_text())
    for row in selected:
        best = row['selected']
        lines.append(f'| {row["window"]} | {row["model"]} | {best["topics"]} | {best["supervision_weight"]:g} | {best["validation_mae"]:.6f} |')
    lines += ['', '### Selected CSSNMF numerical diagnostics', '',
              '| Window | Model | Optimization iterations | Objective stopping criterion met | Inference stopping criterion met |',
              '|---|---|---:|---|---|']
    for d in json.loads((root / 'text_only_cssnmf/diagnostics.json').read_text()):
        lines.append(f'| {d["window"]} | {d["model"]} | {d["n_iter"]} | {d["converged"]} | {d["inference_converged"]} |')
    lines += ['', 'Optimization uses seed 42, up to 300 iterations, tolerance 1e-7, and up to 2,000 text-inference iterations. NMF initialization has a 100-iteration cap and may warn about convergence. A false objective stopping flag means the fit exhausted its iteration budget; its performance is provisional and must not be interpreted as optimized paper CSSNMF performance. Initializations and local optima can matter; one seed and this grid do not establish the best possible CSSNMF performance. Saved diagnostics record selected-model objective histories and stopping flags.', '',
              'The separate unsupervised NMF ridge search selects 20 topics in every fold, the upper boundary of its topic-count grid. Its result is a limited benchmark, not evidence that a larger topic representation cannot improve prediction.', '',
              '## What changes relative to the metadata analysis', '',
              'The previous question was whether descriptions add information after metadata. This question is whether descriptions alone predict revenue at all. Positive text-only results can coexist with no incremental improvement after metadata, because both may encode overlapping information.', '',
              'The primary cohort is also broader than the earlier company-listed cohort, which had 2,660 evaluation films. Consequently, the absolute MAEs across these two reports should not be used to quantify the benefit of metadata. That comparison would require identical films.', '',
              '## Limits and verification', '',
              'These are exploratory results on already inspected release windows. The paired intervals use 2,000 film bootstraps within release year and condition on fitted models and observed years. They do not account for model selection, repeated experiments, changing future release cohorts, or dependence among related films.', '',
              'The sample includes only films with positive recorded revenue. Currency, geographic gross scope, receipt timing, and when overviews became available remain uncertain. Embeddings may encode genre, production scale, temporal language, or other cues rather than narrative themes specifically. The pretrained encoder training data are not temporally audited against these release windows. The results establish predictive association within this dataset, not a causal effect or validated pre-release forecasting system.', '',
              'Tests verify chronological and duplicate exclusions, train-only transforms, paired alignment, the unrestricted primary cohort, target-free CSSNMF inference with no metadata, and equality to the stated unpenalized objective. Input movie and CPI checksums match the repository snapshots. Core environment versions are preserved with the earlier experiment outputs.', '',
              '## Reproduction and saved evidence', '',
              'Run from the repository root:', '',
              '```powershell',
              'python -m experiments.text_only --track ridge --embeddings outputs/minilm_embeddings.npz --output outputs/text_only_ridge',
              'python -m experiments.text_only --track cssnmf --output outputs/text_only_cssnmf',
              'python -m experiments.report_text_only',
              'python -m unittest discover -s experiments -p "test_*.py"',
              '```', '',
              'Each track saves per-film predictions, candidate validation scores, selected hyperparameters, fold counts, and a manifest. CSSNMF also saves topic words and optimization histories. Combined results are in `outputs/text_only_combined_summary.csv`. Original metadata experiments remain intact.', '']
    (reports / 'Movie_Description_Only_Results.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()

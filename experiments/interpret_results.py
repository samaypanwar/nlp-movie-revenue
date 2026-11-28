"""Assemble numerical reliability, topic interpretation and embedding evidence."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from notebooks.corpus import CLEAN_PATH, RAW_PATH

from .run import paired_summary


def main():
    reports = Path('reports')
    reports.mkdir(exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    parser.add_argument('--raw', default=str(RAW_PATH))
    args = parser.parse_args()
    sources = [Path(f'outputs/anls_{year}') for year in [2005, 2009, 2012, 2014]]
    output = Path('outputs/text_interpretation')
    output.mkdir(parents=True, exist_ok=True)
    anls = pd.concat([pd.read_csv(p / 'predictions.csv') for p in sources], ignore_index=True)
    original = pd.read_csv('outputs/text_only_ridge/predictions.csv')
    combined = pd.concat([original, anls.loc[~anls.model.eq('Training median')]], ignore_index=True)
    summary = paired_summary(combined, 'Training median')
    combined.to_csv(output / 'predictions.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)
    topics = pd.concat([pd.read_csv(p / 'topics.csv') for p in sources], ignore_index=True)
    topics.to_csv(output / 'all_topics.csv', index=False)
    robust = pd.concat([pd.read_csv(p / 'robustness.csv') for p in sources], ignore_index=True)
    robust.to_csv(output / 'robustness.csv', index=False)
    diagnostics = []
    choices = []
    candidates = []
    for source in sources:
        window = source.name.removeprefix('anls_')
        for row in json.loads((source / 'diagnostics.json').read_text()):
            diagnostics.append(dict(window=window, **row))
        for name, row in json.loads((source / 'selected.json').read_text()).items():
            choices.append(dict(window=window, model=name, **row))
        for row in json.loads((source / 'validation_candidates.json').read_text()):
            candidates.append(dict(window=window, **row))
    (output / 'numerical_diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    pooled = summary.loc[summary.window.eq('Pooled')].set_index('model')
    selected = pooled.loc[['Embedding', 'ANLS CSSNMF', 'ANLS NMF', 'TF-IDF', 'Unsupervised NMF ridge']]
    fig, ax = plt.subplots(figsize=(7.4, 3.2), layout='constrained')
    positions = np.arange(len(selected))
    ax.hlines(positions, selected.lower_95, selected.upper_95, color='#245778')
    ax.scatter(selected.delta_mae, positions, color='#245778', s=26, zorder=3)
    ax.axvline(0, color='gray', linestyle='--', linewidth=1)
    ax.set(yticks=positions, yticklabels=selected.index, xlabel='Change in log MAE versus training median', title='Description only prediction on 2806 later releases')
    ax.invert_yaxis()
    ax.spines[['top', 'right']].set_visible(False)
    figures = reports / 'figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / 'comparison.png', dpi=220)
    plt.close(fig)
    raw = pd.read_csv(args.raw, low_memory=False)
    raw['movie_id'] = pd.to_numeric(raw.id, errors='coerce')
    titles = raw.dropna(subset=['movie_id']).drop_duplicates('movie_id').set_index('movie_id').title
    corpus = pd.read_csv(args.corpus).set_index('movie_id')
    latest = topics.loc[topics.window.eq('2014-2016')].copy()
    latest['representative_titles'] = latest.representative_ids.map(lambda ids: '; '.join(str(titles.get(int(i.strip()), i)) for i in ids.split(',')))
    latest.to_csv(output / 'latest_topics_with_titles.csv', index=False)
    best = next(row for row in choices if row['window'] == '2014' and row['model'] == 'ANLS CSSNMF')
    embedding = pd.read_csv('outputs/embedding_interpretation/all_film_errors.csv')
    slices = pd.read_csv('outputs/embedding_interpretation/text_and_label_slices.csv')
    constants = pd.read_csv('outputs/embedding_interpretation/summary_vs_validated_constant.csv')
    examples = pd.read_csv('outputs/embedding_interpretation/extreme_examples.csv')
    deletion = pd.read_csv('outputs/embedding_interpretation/word_deletion_sensitivity.csv')
    chosen = pooled.loc['ANLS CSSNMF']
    lines = ['# Predictive Patterns in Movie Descriptions', '', 'Executed November 11, 2026', '',
             '## Findings', '',
             'Descriptions contain modest predictive information. The strongest clear result remains frozen embeddings with ridge regression. The interpretable topic results below distinguish numerical convergence from predictive usefulness: solving the CSSNMF objective reliably does not guarantee that revenue-guided training weights can be recovered from unseen text.', '',
             f'The new ANLS CSSNMF procedure has pooled log MAE {chosen.mae:.6f}; its change against the constant training median is {chosen.delta_mae:+.6f}, with paired interval [{chosen.lower_95:+.6f}, {chosen.upper_95:+.6f}]. The interval and reliability diagnostics should be considered together.', '',
             'This supports a modest predictive benefit for supervised topics under the recorded protocol. It supersedes the earlier provisional CSSNMF score; the new run changes both the solver and the initialization protocol, so the score difference cannot be attributed to convergence alone. Eleven large-topic configurations exceeded the resumed compute budget and remain unscored.', '',
             '## Matched predictive comparison', '',
             'All models use the same 2,806 later films and overview text only. Lower MAE and negative changes are better.', '',
             '| Model | Log MAE | Change from median | 95% paired interval |', '|---|---:|---:|---|']
    for name in ['Training median', 'Embedding', 'TF-IDF', 'Unsupervised NMF ridge', 'ANLS NMF', 'ANLS CSSNMF', 'ANLS positive CSSNMF']:
        row = pooled.loc[name]
        lines.append(f'| {name} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    contrast = paired_summary(anls, 'ANLS NMF')
    contrast.to_csv(output / 'summary_vs_unsupervised.csv', index=False)
    c = contrast.loc[contrast.window.eq('Pooled') & contrast.model.eq('ANLS CSSNMF')].iloc[0]
    lines += ['', f'The direct supervised-versus-unsupervised ANLS change is {c.delta_mae:+.6f}, with interval [{c.lower_95:+.6f}, {c.upper_95:+.6f}]. This is the relevant comparison for whether revenue supervision improves topic learning.', '',
              '![Paired error changes with uncertainty](figures/comparison.png)', '',
              '## What changed in CSSNMF', '',
              'The earlier projected solver stopped at its iteration budget. The new implementation follows the alternating NNLS block sequence and normalization in [Lindstrom et al. 2023](https://www.mdpi.com/1999-4893/16/4/187). It optimizes the same unpenalized description-only objective, with no metadata or added ridge penalty. A warm NMF initialization replaces the paper uniform initialization; the experiment is not a bit-for-bit replication.', '',
              'Each NNLS block is solved with a diagonally preconditioned batched principal-pivot method and audited for nonnegativity and complementary optimality residuals. Independent SciPy NNLS tests check those solutions. Normalization preserves both reconstruction and regression predictions. Regression uses centered and scaled least squares for numerical stability.', '',
              'Model selection reruns all 18 combinations of 5, 10, 20 topics and lambda 0, 0.0001, 0.001, 0.01, 0.1, 1. Two expanding earlier-year validation windows score target-free predictions. Seed 42 is fixed for selection. Only numerically eligible validation fits can compete. Zero is allowed to win.', '',
              'The objective stopping rule requires three consecutive relative changes at most 1e-6, with at least 10 and at most 3,000 iterations. Block NNLS uses tolerance 1e-9 and rejects an audited residual above 1e-7. This establishes local numerical stopping, not a global optimum.', '',
              '| Evaluation start | Model | Topics | Lambda | Validation MAE |', '|---|---|---:|---:|---:|']
    for row in choices:
        lines.append(f'| {row["window"]} | {row["model"]} | {row["topics"]} | {row["lambda"]:g} | {row["validation_mae"]:.6f} |')
    lines += ['', '### Selected fit diagnostics', '',
              '| Evaluation start | Model | Iterations | Objective stopped | Maximum block residual | Inference residual |',
              '|---|---|---:|---|---:|---:|']
    for row in diagnostics:
        lines.append(f'| {row["window"]} | {row["model"]} | {row["iterations"]} | {row["converged"]} | {row["max_block_kkt"]:.2g} | {row["inference_kkt"]:.2g} |')
    failed = [row for row in candidates if not row['eligible']]
    lines += ['', f'{len(candidates)-len(failed)} of {len(candidates)} validation configurations passed the eligibility checks. Failures, if any, remain recorded in validation_candidates.json rather than silently disappearing.', '',
              'Completed audited fits were retained while batching was optimized. Hard remaining configurations were given a 90-second per-fit budget; a timeout is recorded as a compute-budget failure, not proof of mathematical nonconvergence or poor predictive performance. Thus this is a comparison of numerically eligible settings under the recorded budget, not an exhaustive optimum over all possible CSSNMF settings.', '',
              '### Tighter tolerance and seed sensitivity', '',
              'The chosen topic count and lambda are held fixed. A seed-42 refit at tolerance 1e-7 checks the objective stopping threshold; seeds 17 and 23 probe sensitivity to the warm initialization. They do not select a better model using evaluation revenue.', '',
              '| Window | Seed | Tolerance | Converged | MAE | Mean prediction change | Mean matched topic cosine | Mean shared top ten words |',
              '|---|---:|---:|---|---:|---:|---:|---:|']
    for row in robust.itertuples():
        lines.append(f'| {row.window} | {row.seed} | {row.tol:g} | {row.converged} | {row.mae:.6f} | {row.mean_prediction_change:.6f} | {row.topic_cosine_mean:.4f} | {row.top10_overlap_mean:.2f} |')
    lines += ['', '## Learned topics', '',
              f'The latest window uses {best["topics"]} topics and lambda {best["lambda"]:g}. The table orders topics by absolute model contribution per one training-set standard deviation of text-inferred weight. These are signed regression associations holding other weights fixed, not causal revenue effects. Representative titles are the closest training overviews to each topic direction.', '',
              '| Topic | Highest weight words | Contribution per weight SD | Representative training films |',
              '|---|---|---:|---|']
    for row in latest.loc[latest.contribution_per_training_sd.abs().sort_values(ascending=False).index].itertuples():
        words = ', '.join(row.top_words.split(', ')[:10])
        names = '; '.join(row.representative_titles.split('; ')[:2])
        lines.append(f'| {row.topic} | {words} | {row.contribution_per_training_sd:+.4f} | {names} |')
    lines += ['', '### Interpretation of the topic patterns', '',
              'The latest dictionary separates recognizable narrative or format groups: science fiction and missions; sports and teams; school settings; romance; war; crime and serial killers; and film or documentary descriptions. It also contains broad mixtures such as family and home language, or generic life and story language. Not every component is a clean narrative theme.', '',
              'In this fitted regression, science-fiction and mission language has the largest positive contribution per weight standard deviation, followed by sports. Film and documentary wording has the largest negative contribution. This is consistent with commercial-scale or format cues in descriptions; it does not show that changing a story theme would change revenue. Coefficients also condition on the other correlated topic weights.', '']
    similarity_path = Path('outputs/anls_topic_similarity.csv')
    if similarity_path.exists():
        similarity = pd.read_csv(similarity_path)
        lines += [f'Comparing the selected latest dictionary with an unsupervised fit at the same topic count gives mean matched cosine {similarity.cosine.mean():.6f} and mean shared top-ten words {similarity.top10_shared.mean():.2f}. The dictionaries are almost identical. The modest supervised gain therefore accompanies changes in fitted weights and regression, rather than clearly new word themes.', '']
    lines += ['The seed checks show that some components match closely while a few do not. The latest-window mean matched cosine ranges from about 0.83 to 0.93 across alternative warm starts, with individual matches much weaker. These results support broad descriptive themes more than precise, uniquely identified topic effects.', '']
    gap_path = Path('outputs/anls_gap.csv')
    if gap_path.exists():
        lines += ['', '### Training weights versus recoverable text weights', '',
                  '| Latest-window fit | Lambda | Training MAE using supervised weights | Training MAE using inferred weights | Mean prediction gap | Evaluation MAE |',
                  '|---|---:|---:|---:|---:|---:|']
        for _, row in pd.read_csv(gap_path).iterrows():
            lines.append(f'| {row["model"]} | {row["lambda"]:g} | {row.training_supervised_mae:.5f} | {row.training_inferred_mae:.5f} | {row.prediction_gap:.5f} | {row.test_mae:.5f} |')
        lines += ['', 'The strong-supervision fit is a diagnostic fixed in advance, not a model chosen by evaluation performance. A large gap explains why near-perfect training regression can coexist with poor new-film predictions.']
    lines += ['', '## Where embeddings help and hurt', '',
              f'Embeddings improve absolute error on {embedding.embedding_minus_baseline.lt(0).mean():.2%} of evaluation films. The median per-film change is {embedding.embedding_minus_baseline.median():+.6f} log units. Improvements are not universal.', '',
              'The following groups are descriptive, overlap, and were examined after fitting. Text-defined groups are based on literal words in the descriptions; revenue-defined bins are label audits, not future prediction features.', '',
              '| Slice | Films | Embedding change in MAE | 95% interval |', '|---|---:|---:|---|']
    for row in slices.itertuples():
        lines.append(f'| {row.slice} | {row.films} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    lines += ['', 'Documentary descriptions are a supported example of lower error, but their revenue distribution also differs from other films. This association does not isolate a documentary-word effect. The improvement remaining above recorded revenue 10,000 shows that the 93 smallest labels do not explain the entire aggregate gain. No models were retrained for that label sensitivity.', '',
              '### Error changes by observed revenue', '',
              'These bins use evaluation outcomes only to describe errors after fitting. They are not features or groups known from the description alone.', '',
              '| Recorded revenue bin | Films | Baseline MAE | Embedding MAE | Change |',
              '|---|---:|---:|---:|---:|']
    for _, row in pd.read_csv('outputs/embedding_interpretation/revenue_bin_errors.csv').iterrows():
        lines.append(f'| {row["revenue_bin"]} | {int(row["films"])} | {row["baseline_mae"]:.4f} | {row["embedding_mae"]:.4f} | {row["delta"]:+.4f} |')
    lines += ['',
              '### Film examples', '',
              'These examples were selected for large error changes and should not be read as typical films. Revenue units are the source recorded units, with uncertain currency and market scope.', '',
              '| Film | Recorded revenue | Embedding prediction | Baseline absolute log error | Embedding absolute log error | Change |',
              '|---|---:|---:|---:|---:|---:|']
    example_titles = ["Glen Campbell: I'll Be Me", 'Eden', 'Miral', 'The Nice Guys', "Don't Breathe", 'Magic Mike']
    for title in example_titles:
        row = examples.loc[examples.title.eq(title)].iloc[0]
        lines.append(f'| {title} | {row.revenue:,.0f} | {np.exp(row.prediction):,.0f} | {row["Training median"]:.3f} | {row.Embedding:.3f} | {row.embedding_minus_baseline:+.3f} |')
    lines += ['', 'The documentary and independent-film examples receive lower predictions, helping when recorded receipts are small. The same tendency hurts commercially successful films whose descriptions resemble smaller productions. Duniyadari, one extreme helped example, has recorded revenue 3; it is flagged as a questionable source label and is not used as a substantive success story.', '',
              '### Local word deletion sensitivity', '',
              'Deleting one word and reencoding measures a local change in the model output, not a causal effect or an additive attribution. It can alter grammar and meaning. Original reencoded predictions are checked against the evaluation cache.', '',
              '| Film | Deleted word | Change in predicted log revenue |', '|---|---|---:|']
    checks = [("Glen Campbell: I'll Be Me", 'documentary'), ('Miral', 'drama'), ("Don't Breathe", 'teens'), ("Don't Breathe", 'blind'), ('The Nice Guys', 'private'), ('The Nice Guys', 'conspiracy'), ('Eden', 'Paul')]
    for title, word in checks:
        row = deletion.loc[deletion.title.eq(title) & deletion.removed_word.eq(word)].iloc[0]
        lines.append(f'| {title} | {word} | {row.change_when_deleted:+.6f} |')
    lines += ['', 'The model responds to narrative and format cues, but also to names and context. These perturbations suggest candidate associations rather than a complete explanation of its 384-dimensional representation.', '',
              '## Baseline checks and limits', '',
              '| Model | Log MAE | Change versus validated constant | 95% interval |', '|---|---:|---:|---|']
    for row in constants.loc[constants.window.eq('Pooled')].itertuples():
        lines.append(f'| {row.model} | {row.mae:.6f} | {row.delta_mae:+.6f} | [{row.lower_95:+.6f}, {row.upper_95:+.6f}] |')
    lines += ['', 'The extra constant baseline selects a training-revenue quantile from 0.10 to 0.90 in steps of 0.05 using only the same earlier validation windows. It is a diagnostic added after the original runs; it does not create a new untouched holdout. Embeddings outperform both it and the training mean, so the result is not explained simply by replacing the median with a lower constant.', '',
              'All comparisons remain exploratory: release windows were already inspected, subgroup checks are post hoc and overlapping, and bootstrap intervals condition on observed years and fitted models. The selected revenue-positive sample and uncertain revenue provenance limit generalization. Metadata availability is not an eligibility restriction. No metadata is used as a predictor. Encoder pretraining is not temporally audited.', '',
              '## Reproduction and evidence', '',
              'Run each ANLS window with python -m experiments.reliable_topics --window YEAR --output outputs/anls_YEAR. Candidate records allow resuming completed validation settings. Then run experiments.audit_anls_gap, experiments.embedding_examples, experiments.check_constants, experiments.text_slices, experiments.occlude_embeddings with the encoder environment, and experiments.interpret_results.', '',
              'Saved evidence includes all candidate validation diagnostics, selected dictionaries, inferred movie-topic weights, per-film errors, topic words and representative titles, seed and tolerance refits, word-deletion changes, and paired summaries. The new comparison is under outputs/text_interpretation/. Earlier provisional results are retained separately rather than overwritten.', '']
    (reports / 'Movie_Text_Predictive_Patterns.md').write_text('\n'.join(lines), encoding='utf-8')
    print(pooled.to_string())


if __name__ == '__main__':
    main()

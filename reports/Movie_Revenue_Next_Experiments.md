# Tuned Ridge and CSSNMF Movie Revenue Experiments

Run date November 11, 2026

These experiments address the secondary question of incremental value beyond metadata. The primary question of whether descriptions alone predict revenue is addressed in [Movie Description Only Results](Movie_Description_Only_Results.md).

## Main findings

Tuning improves the metadata-only baseline from 1.665395 to 1.651346 pooled log MAE. Tuned embeddings achieve 1.651339, effectively the same result; their paired change is -0.000007 with interval [-0.011826, 0.012397]. Tuned TF-IDF and NMF also provide no clear pooled improvement. The implemented CSSNMF variant performs worse, with much larger losses under stronger supervision.

These are executed local experiments on the repository cohort, rather than copied results from the original report. Hyperparameters are selected using earlier-year validation, and every comparison uses the same 2,660 outer evaluation films.

## Pooled results

Lower log MAE is better. Changes and paired 95% intervals below use tuned metadata controls as the reference. Duplicate controls rows are omitted.

| Experiment | Model | Log MAE | Change | 95% interval |
|---|---|---:|---:|---|
| Ridge tuning | Fixed NMF alpha 1 | 1.667205 | +0.015859 | [+0.003619, +0.030103] |
| Ridge tuning | Fixed TF-IDF alpha 1 | 1.758696 | +0.107350 | [+0.079256, +0.137064] |
| Ridge tuning | Fixed controls alpha 1 | 1.665395 | +0.014049 | [+0.002066, +0.028234] |
| Ridge tuning | Fixed embedding alpha 1 | 1.690578 | +0.039232 | [+0.015500, +0.063397] |
| Ridge tuning | Tuned NMF | 1.651242 | -0.000104 | [-0.000372, +0.000151] |
| Ridge tuning | Tuned TF-IDF | 1.651566 | +0.000220 | [-0.003821, +0.004420] |
| Ridge tuning | Tuned controls | 1.651346 | +0.000000 | [+0.000000, +0.000000] |
| Ridge tuning | Tuned embedding | 1.651339 | -0.000007 | [-0.011826, +0.012397] |
| CSSNMF initial grid | CSSNMF | 2.057609 | +0.406263 | [+0.356537, +0.455184] |
| CSSNMF initial grid | Unsupervised NMF matched | 1.656970 | +0.005624 | [+0.001030, +0.010331] |
| CSSNMF weak supervision | CSSNMF | 1.658434 | +0.007088 | [+0.001938, +0.012487] |
| CSSNMF weak supervision | Unsupervised NMF matched | 1.656970 | +0.005624 | [+0.001030, +0.010331] |

The improvement from tuning controls alone is -0.014049 log MAE, with paired interval [-0.028234, -0.002066]. Tuning therefore matters to the baseline, while the tuned plot additions do not establish incremental pooled value.

### Embedding performance by release window

| Window | Tuned controls MAE | Tuned embedding MAE | Change | 95% paired interval |
|---|---:|---:|---:|---|
| 2005-2008 | 1.484423 | 1.476746 | -0.007678 | [-0.012689, -0.002861] |
| 2009-2011 | 1.662297 | 1.673315 | +0.011018 | [-0.021746, +0.042529] |
| 2012-2013 | 1.933610 | 1.942811 | +0.009200 | [-0.028049, +0.047607] |
| 2014-2016 | 1.647137 | 1.639387 | -0.007750 | [-0.030679, +0.015480] |

## Ridge selections

Each cell shows ridge alpha and plot-block weight. The metadata-only model tunes alpha independently. Text weights change the relative penalty on plot features.

| Window | Model | Alpha | Plot weight | Validation MAE |
|---|---|---:|---:|---:|
| 2005-2008 | Tuned controls | 1 | 1 | 1.559370 |
| 2005-2008 | Tuned TF-IDF | 1 | 0.1 | 1.557985 |
| 2005-2008 | Tuned NMF | 1 | 0.1 | 1.559362 |
| 2005-2008 | Tuned embedding | 1 | 0.1 | 1.554268 |
| 2009-2011 | Tuned controls | 10 | 1 | 1.439846 |
| 2009-2011 | Tuned TF-IDF | 10 | 0.1 | 1.439782 |
| 2009-2011 | Tuned NMF | 10 | 0.1 | 1.439847 |
| 2009-2011 | Tuned embedding | 1 | 0.1 | 1.435828 |
| 2012-2013 | Tuned controls | 10 | 1 | 1.567866 |
| 2012-2013 | Tuned TF-IDF | 10 | 0.1 | 1.567862 |
| 2012-2013 | Tuned NMF | 10 | 0.1 | 1.567866 |
| 2012-2013 | Tuned embedding | 1 | 0.1 | 1.565988 |
| 2014-2016 | Tuned controls | 10 | 1 | 1.739583 |
| 2014-2016 | Tuned TF-IDF | 10 | 1 | 1.737178 |
| 2014-2016 | Tuned NMF | 10 | 1 | 1.739550 |
| 2014-2016 | Tuned embedding | 10 | 1 | 1.735641 |

The searched alphas are 0.01, 0.1, 1, 10, 100, and 1000; plot weights are 0.1, 1, and 10. A selected weight of 0.1 is at the lower grid boundary, so the text-weight search is not exhaustive. Shrinking a plot block can make a combined model nearly identical to controls alone; that is not evidence of a useful text contribution.

## CSSNMF comparison

The implementation jointly learns nonnegative topics and a signed revenue regression including metadata. Topic dictionary rows have unit L1 norm. Its objective is:

    [ ||X-WH||²_F + lambda (||y-b-C beta-W theta||² + alpha ||[beta,theta]||²) ] / n

This is a proposed metadata-aware, regularized variant of the [published CSSNMF formulation](https://www.mdpi.com/1999-4893/16/4/187). It uses TF-IDF, projected gradient updates with backtracking, and ridge regression. It is not a reproduction of the published solver. New-film topic weights are inferred from text without revenue labels.

Both topic experiments select between 5 and 10 topics. The initial grid compares lambda 0, 0.1, and 1. The weaker-supervision follow-up compares 0, 0.0001, 0.001, and 0.01. Each experiment selects its unsupervised model from lambda zero and supervised model from positive weights separately. The regression alpha is inherited from tuned controls and held the same for both, rather than independently tuned for CSSNMF. Seed is 42.

| Grid | Window | Selected topics | Selected positive lambda | Validation MAE |
|---|---|---:|---:|---:|
| Initial | 2005-2008 | 5 | 0.1 | 1.603736 |
| Initial | 2009-2011 | 5 | 0.1 | 1.679638 |
| Initial | 2012-2013 | 10 | 0.1 | 1.888672 |
| Initial | 2014-2016 | 10 | 1 | 2.137433 |
| Weak | 2005-2008 | 5 | 0.0001 | 1.562482 |
| Weak | 2009-2011 | 5 | 0.0001 | 1.442886 |
| Weak | 2012-2013 | 10 | 0.0001 | 1.571001 |
| Weak | 2014-2016 | 10 | 0.0001 | 1.743911 |

In the weak grid, supervised CSSNMF changes pooled MAE relative to its matched unsupervised comparator by +0.001464, with paired interval [+0.000775, +0.002209]. This directly tests supervised topic learning within the implemented variant.

The stronger-supervision grid performs substantially worse out of sample. A diagnostic checks the difference between predictions using supervised training weights and predictions using topic weights inferred from the same training text. A large gap means label-guided training weights cannot be reproduced by text inference; lower training error therefore need not translate to new films.

The saved diagnostic is `outputs/cssnmf_training_inference_gap.csv`. The initial-grid fits show:

| Window | Training MAE with supervised weights | Training MAE with text-inferred weights | Mean prediction gap |
|---|---:|---:|---:|
| 2005-2008 | 0.0090 | 1.5936 | 1.5883 |
| 2009-2011 | 0.0116 | 1.6157 | 1.6098 |
| 2012-2013 | 0.0110 | 1.6936 | 1.6872 |
| 2014-2016 | 0.0043 | 1.8276 | 1.8261 |

All four selected initial-grid models satisfy the implemented objective and inference stopping criteria. The gap is therefore not explained by an obvious failure to run text inference to its stopping tolerance. These criteria establish numerical stopping, not global optimality.

### Optimization tolerance check

All selected weak-supervision fits initially stopped after one outer optimization iteration at tolerance 1e-4. To check that this was not masking a useful improvement, the same selected configurations were refitted at tolerance 1e-8 with up to 300 optimization iterations and 300 inference iterations. This check keeps hyperparameters fixed and does not repeat model selection.

| Window | Default MAE | Tighter optimization MAE | Change | Tight iterations |
|---|---:|---:|---:|---:|
| 2005-2008 | 1.500632 | 1.505929 | +0.005297 | 49 |
| 2009-2011 | 1.668643 | 1.671655 | +0.003011 | 30 |
| 2012-2013 | 1.932900 | 1.933738 | +0.000838 | 12 |
| 2014-2016 | 1.649675 | 1.650557 | +0.000882 | 4 |

All four tighter fits and their text inference meet the implemented stopping criteria. Error increases slightly in each window. This fixed-configuration check does not reveal a gain hidden by early stopping, but it is not a replacement for a full hyperparameter search at tighter tolerance.

## Evaluation and verification

Outer windows are 2005–2008, 2009–2011, 2012–2013, and 2014–2016, with 806, 678, 461, and 715 films. Inner validation uses the two three-year windows immediately preceding each outer start. All transforms are fitted only on the corresponding earlier training films. Training excludes exact normalized overview matches to validation or test overviews.

The raw movie and CPI inputs match both checksums recorded by the repository. Rebuilding reproduces 32,105 cleaned overviews and 6,348 films with positive revenue and known dates. The frozen encoder uses all-MiniLM-L6-v2 at revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, with the original tokenizer-window pooling.

Tests cover ridge selection and prediction, chronological and duplicate exclusions, train-only preprocessing, paired row alignment, CSSNMF objective calculation and descent, topic constraints, label-free inference, zero-supervision dictionary independence, and agreement of inference with independent nonnegative least squares.

## Limits and next decisions

The results remain exploratory. The last window was already inspected in the original project, and the weak-supervision grid was introduced after diagnosing the first grid. Bootstrap intervals condition on observed years and fitted models, and do not incorporate model selection or repeated experimentation. They are not confirmation on a new holdout.

CSSNMF uses one seed, a small topic-count grid, and a fixed inherited regression penalty. Initial NMF fits can hit their 100-iteration limit, and some supervised optimization fits can also reach their limit. Saved objective histories and convergence diagnostics should be checked before treating this as an optimized CSSNMF benchmark. A negative result here applies to the tested implementation and settings, not every supervised topic model.

Local core experiments use Python 3.11.9 and the recorded installed scientific libraries rather than the original Python 3.14 Poetry environment. The fixed baseline is close to the reported original value but is not bit-for-bit identical; all new comparisons are internally matched in this local environment. Solver tolerance is explicitly 1e-6.

Before expanding the model search, the useful next decisions are whether to prioritize predictive accuracy with a nonlinear head, or revise CSSNMF to reduce the supervised-weight versus inferred-weight mismatch. Joint tuning of CSSNMF regularization, additional seeds, and stronger convergence checks would be needed for a broader comparison.

## Files and reproduction

Run instructions and the exact objective are in [experiments/README.md](../experiments/README.md). Each result directory preserves a manifest, every candidate validation score, per-film predictions, paired summaries, and topic diagnostics. Core and encoder environment inventories are saved under `outputs/`.

- `outputs/ridge_with_embeddings/` contains the complete ridge comparison.
- `outputs/cssnmf_initial/` contains the first supervised topic grid.
- `outputs/cssnmf_weak/` contains the weaker-supervision follow-up.
- `outputs/combined_summary.csv` collects all window and pooled results.

Per-film outputs and model caches are ignored by Git; this report records the results.

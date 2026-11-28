# Movie description follow-up experiments

Executed November 28, 2026.

## Findings

The lowest pooled log MAE among the prespecified comparisons is 2.275646 for Embedding median regression. Model settings were selected with earlier validation films, not these evaluation scores. Ranking methods by their pooled evaluation result is descriptive and does not provide an untouched estimate for a newly selected winner.

Median regression reduces log MAE by 6.47% against the constant training median, a paired change of -0.157473 with interval [-0.1832, -0.1304]. It also improves on both the original embedding ridge and the standardized ridge comparator. This supports retaining median regression as a useful description-only benchmark under the tested protocol.

The selected lexical procedure scores slightly better than the old unigram baseline, but that paired interval includes zero. It remains worse than the original embedding ridge. The style baseline does not improve on the constant baseline. None of the name/boilerplate perturbations has a clear pooled effect against its matched original-text comparator. Boosted trees do not establish a pooled gain over original ridge in their paired interval. These results favor a better regression head on the existing embeddings over expanding the topic-model search at this point.

Every model below predicts the same 2,806 films across 2005–2008, 2009–2011, 2012–2013, and 2014–2016. The cohort contains 6,348 films with positive recorded revenue and valid dates; no company or CPI coverage is required. Predictors use descriptions only. Dates define training and validation membership.

![Paired follow-up comparisons](figures/followup_comparison.png)

## Main comparison

Changes are relative to the original frozen MiniLM embedding ridge. Negative changes favor the comparison. Intervals use 2,000 paired film bootstraps within release year, conditional on fitted models and observed years.

| Model | Log MAE | Change vs original embedding | 95% paired interval |
|---|---:|---:|---|
| Training median | 2.433119 | +0.096848 | [+0.0594, +0.1365] |
| Original TF-IDF ridge | 2.411545 | +0.075274 | [+0.0390, +0.1095] |
| Original embedding ridge | 2.336271 | +0.000000 | [+0.0000, +0.0000] |
| Selected lexical | 2.395368 | +0.059097 | [+0.0228, +0.0937] |
| Standardized embedding ridge | 2.326698 | -0.009573 | [-0.0181, -0.0012] |
| Embedding median regression | 2.275646 | -0.060625 | [-0.0873, -0.0342] |
| Description style | 2.486098 | +0.149827 | [+0.1168, +0.1816] |
| Embedding person_masked | 2.338743 | +0.002472 | [-0.0137, +0.0181] |
| Embedding boilerplate_removed | 2.331646 | -0.004625 | [-0.0160, +0.0069] |
| Embedding both | 2.342882 | +0.006611 | [-0.0112, +0.0250] |
| Embedding boosted trees | 2.314522 | -0.021749 | [-0.0530, +0.0084] |

## Lexical baseline

The fixed search includes the original alphabetic unigram TF-IDF configuration and four unigram/bigram configurations crossing English stop-word removal with linear or sublinear term frequency. All use min_df=2, L2 normalization, no vocabulary cap, and ridge alpha 0.1, 1, 10, 100, 1000. Representation and alpha are selected jointly using pooled earlier-validation MAE.

The reference unigram predictions reproduce the saved original TF-IDF predictions. The per-configuration scores below describe fixed configurations; the Selected lexical row above is the actual validation-selected procedure.

| Configuration | Log MAE | Change vs original embedding | 95% paired interval |
|---|---:|---:|---|
| Lexical bigram_stop0_sublinear0 | 2.387162 | +0.050891 | [+0.0156, +0.0839] |
| Lexical bigram_stop0_sublinear1 | 2.387798 | +0.051528 | [+0.0165, +0.0834] |
| Lexical bigram_stop1_sublinear0 | 2.401323 | +0.065052 | [+0.0251, +0.1032] |
| Lexical bigram_stop1_sublinear1 | 2.400338 | +0.064067 | [+0.0240, +0.1017] |
| Lexical unigram | 2.411545 | +0.075274 | [+0.0390, +0.1095] |

The validation-selected lexical procedure changes MAE against the old unigram model by -0.016177, with interval [-0.0386, +0.0053].

## Regression loss and scaling

Median regression uses QuantileRegressor at quantile 0.5, HiGHS, and L1 alpha 0.001, 0.01, 0.1, 1. Each embedding dimension is standardized on its own training films. A standardized ridge comparator searches alpha 0.1, 1, 10, 100, 1000. The original embedding ridge uses unstandardized unit-normalized vectors. Median regression changes both the loss and the penalty family; any difference cannot be attributed solely to MAE alignment.

Median regression changes MAE relative to standardized ridge by -0.051052, with interval [-0.0784, -0.0240].

Standardized ridge selects alpha 1000 in every window, the upper grid boundary. Median regression selects alpha 0.01 in the first two windows and 0.001 in the last two, the lower grid boundary. These are results for the stated grids, not evidence that either model is fully tuned.

## What the text signal uses

The writing-style baseline uses log word and character counts, sentence count, average word length, type-token ratio, punctuation rate, uppercase rate, and digit rate. It uses training-only standardization and the same five-alpha ridge grid as the lexical experiment.

Person masking uses the fixed NLTK English multiclass maximum-entropy entity recognizer with the English averaged-perceptron POS tagger, Punkt sentence boundaries, and Treebank word spans. Only PERSON spans are replaced with `someone`. The resource versions and archive hashes are recorded locally. The recognizer is not trained or tuned using movie revenue.

Boilerplate removal drops whole sentences matching `directed by`, `produced by`, `starring`, `documentary`/`documentaries`, or `based on`, case-insensitively. The combination removes those same original sentences and masks persons in retained sentences. Empty results become `[description removed]`.

NLTK version: 3.10.4. Encoder: sentence-transformers/all-MiniLM-L6-v2, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Reencoding 16 original descriptions, including the four longest, differs from the saved cache by at most 7.66e-08 per coordinate. Unchanged descriptions reuse the original cache; changed descriptions use the same token-window pooling and normalization.

| Variant | Changed descriptions | Empty-description fallbacks |
|---|---:|---:|
| person_masked | 4227 | 0 |
| boilerplate_removed | 308 | 76 |
| both | 4276 | 76 |

Every transformed model searches ridge alpha 0.001, 0.01, 0.1, 1, 10, 100, 1000. Training excludes original overview duplicates and exact transformed-text duplicates of the validation/evaluation set. For each variant, a separately tuned original-embedding comparator uses exactly the same permitted training rows. The following comparisons therefore control for training membership:

| Variant | Original-text matched MAE | Transformed-text MAE | Change | 95% paired interval |
|---|---:|---:|---:|---|
| person_masked | 2.336271 | 2.338743 | +0.002472 | [-0.0137, +0.0181] |
| boilerplate_removed | 2.336827 | 2.331646 | -0.005181 | [-0.0162, +0.0058] |
| both | 2.336827 | 2.342882 | +0.006055 | [-0.0111, +0.0239] |

| Window | Variant | Extra outer training exclusions | Extra inner training exclusions |
|---|---|---:|---|
| 2005-2008 | person_masked | 0 | [0, 0] |
| 2005-2008 | boilerplate_removed | 26 | [16, 18] |
| 2005-2008 | both | 26 | [16, 18] |
| 2009-2011 | person_masked | 0 | [0, 0] |
| 2009-2011 | boilerplate_removed | 41 | [19, 30] |
| 2009-2011 | both | 41 | [19, 30] |
| 2012-2013 | person_masked | 0 | [0, 0] |
| 2012-2013 | boilerplate_removed | 53 | [30, 41] |
| 2012-2013 | both | 53 | [30, 41] |
| 2014-2016 | person_masked | 0 | [0, 0] |
| 2014-2016 | boilerplate_removed | 62 | [37, 50] |
| 2014-2016 | both | 62 | [37, 50] |

### Person-recognition quality check

A fixed-seed sample of 50 detected spans was manually reviewed from text context, without revenue labels. The annotations are {'person_or_named_character': 45, 'not_person': 4, 'ambiguous': 1}. This checks detected-span precision qualitatively; it does not measure missed names or establish general NER accuracy. False positives in this sample include Meet, Air Force, Pompe disease, and Mother Nature. Some correct person detections cover only part of a full name, leaving identifying tokens behind. The person_or_named_character label includes fictional and nonhuman named characters; it is not a measure of human-person accuracy. The sample and notes are saved with the local outputs.

Masking changes referential information and may damage narrative meaning. The recognizer also makes mistakes. Removing a whole sentence can remove actual plot information and documentary identity. These perturbations cannot establish memorization, causal effects, or a clean separation of story content from nuisance cues.

## Nonlinear embedding head

HistGradientBoostingRegressor uses absolute_error loss, learning_rate=0.05, max_iter=200, l2_regularization=1, random_state=42, and early_stopping=False. The four candidates cross max_leaf_nodes 7/15 with min_samples_leaf 20/50. There is no random internal validation split. Embedding coordinates are not interpreted as linguistic features.

## Performance by release window

| Window | Model | Films | Log MAE | Change vs original embedding | 95% paired interval |
|---|---|---:|---:|---:|---|
| 2005-2008 | Description style | 868 | 2.248220 | +0.064753 | [+0.0014, +0.1291] |
| 2005-2008 | Embedding boilerplate_removed | 868 | 2.179495 | -0.003972 | [-0.0206, +0.0136] |
| 2005-2008 | Embedding boosted trees | 868 | 2.080853 | -0.102615 | [-0.1582, -0.0476] |
| 2005-2008 | Embedding both | 868 | 2.178018 | -0.005450 | [-0.0436, +0.0342] |
| 2005-2008 | Embedding median regression | 868 | 2.077794 | -0.105674 | [-0.1579, -0.0533] |
| 2005-2008 | Embedding person_masked | 868 | 2.174584 | -0.008884 | [-0.0451, +0.0281] |
| 2005-2008 | Selected lexical | 868 | 2.221000 | +0.037533 | [-0.0299, +0.1071] |
| 2005-2008 | Standardized embedding ridge | 868 | 2.175463 | -0.008005 | [-0.0185, +0.0030] |
| 2009-2011 | Description style | 729 | 2.524910 | +0.170205 | [+0.1182, +0.2239] |
| 2009-2011 | Embedding boilerplate_removed | 729 | 2.358760 | +0.004054 | [-0.0070, +0.0166] |
| 2009-2011 | Embedding boosted trees | 729 | 2.354977 | +0.000272 | [-0.0518, +0.0520] |
| 2009-2011 | Embedding both | 729 | 2.385332 | +0.030626 | [+0.0078, +0.0538] |
| 2009-2011 | Embedding median regression | 729 | 2.330071 | -0.024634 | [-0.0713, +0.0227] |
| 2009-2011 | Embedding person_masked | 729 | 2.374662 | +0.019957 | [-0.0004, +0.0405] |
| 2009-2011 | Selected lexical | 729 | 2.435087 | +0.080381 | [+0.0186, +0.1458] |
| 2009-2011 | Standardized embedding ridge | 729 | 2.352672 | -0.002033 | [-0.0252, +0.0209] |
| 2012-2013 | Description style | 481 | 2.772638 | +0.171436 | [+0.1042, +0.2418] |
| 2012-2013 | Embedding boilerplate_removed | 481 | 2.593448 | -0.007754 | [-0.0504, +0.0371] |
| 2012-2013 | Embedding boosted trees | 481 | 2.661540 | +0.060339 | [-0.0052, +0.1292] |
| 2012-2013 | Embedding both | 481 | 2.616101 | +0.014900 | [-0.0148, +0.0441] |
| 2012-2013 | Embedding median regression | 481 | 2.560058 | -0.041143 | [-0.1079, +0.0263] |
| 2012-2013 | Embedding person_masked | 481 | 2.611003 | +0.009801 | [-0.0145, +0.0341] |
| 2012-2013 | Selected lexical | 481 | 2.678925 | +0.077723 | [-0.0041, +0.1535] |
| 2012-2013 | Standardized embedding ridge | 481 | 2.571895 | -0.029307 | [-0.0520, -0.0050] |
| 2014-2016 | Description style | 728 | 2.541533 | +0.216578 | [+0.1396, +0.2936] |
| 2014-2016 | Embedding boilerplate_removed | 728 | 2.312928 | -0.012028 | [-0.0337, +0.0096] |
| 2014-2016 | Embedding boosted trees | 728 | 2.323336 | -0.001620 | [-0.0699, +0.0693] |
| 2014-2016 | Embedding both | 728 | 2.316423 | -0.008533 | [-0.0479, +0.0308] |
| 2014-2016 | Embedding median regression | 728 | 2.269133 | -0.055823 | [-0.1065, -0.0045] |
| 2014-2016 | Embedding person_masked | 728 | 2.318617 | -0.006338 | [-0.0401, +0.0272] |
| 2014-2016 | Selected lexical | 728 | 2.376144 | +0.051188 | [-0.0282, +0.1295] |
| 2014-2016 | Standardized embedding ridge | 728 | 2.319000 | -0.005955 | [-0.0168, +0.0046] |

## Selected settings

| Task | Window | Model | Selected settings | Validation MAE |
|---|---|---|---|---:|
| lexical | 2005-2008 | Selected lexical | {'configuration': 'bigram_stop1_sublinear0', 'alpha': 1} | 2.166361 |
| lexical | 2009-2011 | Selected lexical | {'configuration': 'bigram_stop0_sublinear0', 'alpha': 1} | 2.189559 |
| lexical | 2012-2013 | Selected lexical | {'configuration': 'bigram_stop0_sublinear1', 'alpha': 1} | 2.333363 |
| lexical | 2014-2016 | Selected lexical | {'configuration': 'bigram_stop0_sublinear1', 'alpha': 1} | 2.463343 |
| median | 2005-2008 | Standardized embedding ridge | {'alpha': 1000} | 2.132965 |
| median | 2005-2008 | Embedding median regression | {'alpha': 0.01} | 1.980465 |
| median | 2009-2011 | Standardized embedding ridge | {'alpha': 1000} | 2.143742 |
| median | 2009-2011 | Embedding median regression | {'alpha': 0.01} | 2.021923 |
| median | 2012-2013 | Standardized embedding ridge | {'alpha': 1000} | 2.277771 |
| median | 2012-2013 | Embedding median regression | {'alpha': 0.001} | 2.203153 |
| median | 2014-2016 | Standardized embedding ridge | {'alpha': 1000} | 2.406140 |
| median | 2014-2016 | Embedding median regression | {'alpha': 0.001} | 2.356902 |
| style | 2005-2008 | Description style | {'alpha': 0.1} | 2.248024 |
| style | 2009-2011 | Description style | {'alpha': 0.1} | 2.229627 |
| style | 2012-2013 | Description style | {'alpha': 0.1} | 2.399712 |
| style | 2014-2016 | Description style | {'alpha': 1} | 2.561575 |
| ablations | 2005-2008 | Embedding person_masked | {'alpha': 10} | 2.144492 |
| ablations | 2005-2008 | Original embedding matched person_masked | {'alpha': 1} | 2.139576 |
| ablations | 2005-2008 | Embedding boilerplate_removed | {'alpha': 1} | 2.144083 |
| ablations | 2005-2008 | Original embedding matched boilerplate_removed | {'alpha': 1} | 2.139167 |
| ablations | 2005-2008 | Embedding both | {'alpha': 10} | 2.143736 |
| ablations | 2005-2008 | Original embedding matched both | {'alpha': 1} | 2.139167 |
| ablations | 2009-2011 | Embedding person_masked | {'alpha': 10} | 2.148752 |
| ablations | 2009-2011 | Original embedding matched person_masked | {'alpha': 10} | 2.145994 |
| ablations | 2009-2011 | Embedding boilerplate_removed | {'alpha': 10} | 2.149267 |
| ablations | 2009-2011 | Original embedding matched boilerplate_removed | {'alpha': 10} | 2.146509 |
| ablations | 2009-2011 | Embedding both | {'alpha': 10} | 2.153773 |
| ablations | 2009-2011 | Original embedding matched both | {'alpha': 10} | 2.146509 |
| ablations | 2012-2013 | Embedding person_masked | {'alpha': 10} | 2.291025 |
| ablations | 2012-2013 | Original embedding matched person_masked | {'alpha': 10} | 2.276474 |
| ablations | 2012-2013 | Embedding boilerplate_removed | {'alpha': 1} | 2.275179 |
| ablations | 2012-2013 | Original embedding matched boilerplate_removed | {'alpha': 10} | 2.277789 |
| ablations | 2012-2013 | Embedding both | {'alpha': 10} | 2.298283 |
| ablations | 2012-2013 | Original embedding matched both | {'alpha': 10} | 2.277789 |
| ablations | 2014-2016 | Embedding person_masked | {'alpha': 1} | 2.423372 |
| ablations | 2014-2016 | Original embedding matched person_masked | {'alpha': 1} | 2.401703 |
| ablations | 2014-2016 | Embedding boilerplate_removed | {'alpha': 1} | 2.403713 |
| ablations | 2014-2016 | Original embedding matched boilerplate_removed | {'alpha': 1} | 2.401598 |
| ablations | 2014-2016 | Embedding both | {'alpha': 1} | 2.425779 |
| ablations | 2014-2016 | Original embedding matched both | {'alpha': 1} | 2.401598 |
| nonlinear | 2005-2008 | Embedding boosted trees | {'max_leaf_nodes': 15, 'min_samples_leaf': 50} | 1.997028 |
| nonlinear | 2009-2011 | Embedding boosted trees | {'max_leaf_nodes': 7, 'min_samples_leaf': 50} | 2.043142 |
| nonlinear | 2012-2013 | Embedding boosted trees | {'max_leaf_nodes': 7, 'min_samples_leaf': 50} | 2.238693 |
| nonlinear | 2014-2016 | Embedding boosted trees | {'max_leaf_nodes': 15, 'min_samples_leaf': 50} | 2.401714 |

## Runtime and reproducibility

| Task | Elapsed seconds |
|---|---:|
| lexical | 22.3 |
| median | 576.9 |
| style | 6.7 |
| ablations | 24.8 |
| nonlinear | 167.8 |

Elapsed times include validation and final fits and summary generation; tasks may overlap in wall time. Regression fits use one thread; encoding uses two CPU threads. Manifests record library versions, corpus/cache hashes, all candidates, selected settings, and model iterations. NER preparation and encoding have separate provenance manifests.

A Windows physical-core detection warning during boosted-tree fitting fell back to counting logical cores; the one-thread fit limit remained in place. All specified candidates and outer fits completed.

The original release windows were already inspected. These experiments were specified before their new evaluation scores were examined, but they remain exploratory on reused evaluation films. The grids are small; boundary selections are reported without expanding them using outer-test feedback. Paired intervals do not account for model selection, multiple comparisons, franchise dependence, uncertain revenue provenance, or pretrained-model exposure to historical films. No claim of accurate prospective box-office forecasting follows from a small MAE improvement.

## Files and commands

Run commands are in [experiments/README.md](../experiments/README.md). The new output root is `outputs/followup_2026_11_28/`; per-film outputs and model caches are ignored by Git. Local task prompts remain ignored and are not part of the repository contents.

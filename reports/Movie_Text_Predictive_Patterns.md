# Predictive Patterns in Movie Descriptions

Executed November 11, 2026

## Findings

Descriptions contain modest predictive information. The strongest clear result remains frozen embeddings with ridge regression. The interpretable topic results below distinguish numerical convergence from predictive usefulness: solving the CSSNMF objective reliably does not guarantee that revenue-guided training weights can be recovered from unseen text.

The new ANLS CSSNMF procedure has pooled log MAE 2.396512; its change against the constant training median is -0.036607, with paired interval [-0.068773, -0.005109]. The interval and reliability diagnostics should be considered together.

This supports a modest predictive benefit for supervised topics under the recorded protocol. It supersedes the earlier provisional CSSNMF score; the new run changes both the solver and the initialization protocol, so the score difference cannot be attributed to convergence alone. Eleven large-topic configurations exceeded the resumed compute budget and remain unscored.

## Matched predictive comparison

All models use the same 2,806 later films and overview text only. Lower MAE and negative changes are better.

| Model | Log MAE | Change from median | 95% paired interval |
|---|---:|---:|---|
| Training median | 2.433119 | +0.000000 | [+0.000000, +0.000000] |
| Embedding | 2.336271 | -0.096848 | [-0.136487, -0.059395] |
| TF-IDF | 2.411545 | -0.021574 | [-0.059884, +0.014768] |
| Unsupervised NMF ridge | 2.419114 | -0.014005 | [-0.041345, +0.012188] |
| ANLS NMF | 2.419084 | -0.014035 | [-0.041356, +0.012167] |
| ANLS CSSNMF | 2.396512 | -0.036607 | [-0.068773, -0.005109] |
| ANLS positive CSSNMF | 2.396512 | -0.036607 | [-0.068773, -0.005109] |

The direct supervised-versus-unsupervised ANLS change is -0.022572, with interval [-0.032285, -0.013422]. This is the relevant comparison for whether revenue supervision improves topic learning.

![Paired error changes with uncertainty](figures/comparison.png)

## What changed in CSSNMF

The earlier projected solver stopped at its iteration budget. The new implementation follows the alternating NNLS block sequence and normalization in [Lindstrom et al. 2023](https://www.mdpi.com/1999-4893/16/4/187). It optimizes the same unpenalized description-only objective, with no metadata or added ridge penalty. A warm NMF initialization replaces the paper uniform initialization; the experiment is not a bit-for-bit replication.

Each NNLS block is solved with a diagonally preconditioned batched principal-pivot method and audited for nonnegativity and complementary optimality residuals. Independent SciPy NNLS tests check those solutions. Normalization preserves both reconstruction and regression predictions. Regression uses centered and scaled least squares for numerical stability.

Model selection reruns all 18 combinations of 5, 10, 20 topics and lambda 0, 0.0001, 0.001, 0.01, 0.1, 1. Two expanding earlier-year validation windows score target-free predictions. Seed 42 is fixed for selection. Only numerically eligible validation fits can compete. Zero is allowed to win.

The objective stopping rule requires three consecutive relative changes at most 1e-6, with at least 10 and at most 3,000 iterations. Block NNLS uses tolerance 1e-9 and rejects an audited residual above 1e-7. This establishes local numerical stopping, not a global optimum.

| Evaluation start | Model | Topics | Lambda | Validation MAE |
|---|---|---:|---:|---:|
| 2005 | ANLS NMF | 20 | 0 | 2.208637 |
| 2005 | ANLS CSSNMF | 20 | 0.0001 | 2.203459 |
| 2005 | ANLS positive CSSNMF | 20 | 0.0001 | 2.203459 |
| 2009 | ANLS NMF | 20 | 0 | 2.202926 |
| 2009 | ANLS CSSNMF | 20 | 0.0001 | 2.201987 |
| 2009 | ANLS positive CSSNMF | 20 | 0.0001 | 2.201987 |
| 2012 | ANLS NMF | 20 | 0 | 2.355470 |
| 2012 | ANLS CSSNMF | 20 | 0.0001 | 2.348468 |
| 2012 | ANLS positive CSSNMF | 20 | 0.0001 | 2.348468 |
| 2014 | ANLS NMF | 20 | 0 | 2.485923 |
| 2014 | ANLS CSSNMF | 20 | 0.0001 | 2.460726 |
| 2014 | ANLS positive CSSNMF | 20 | 0.0001 | 2.460726 |

### Selected fit diagnostics

| Evaluation start | Model | Iterations | Objective stopped | Maximum block residual | Inference residual |
|---|---|---:|---|---:|---:|
| 2005 | ANLS NMF | 10 | True | 1e-15 | 6.4e-16 |
| 2005 | ANLS CSSNMF | 10 | True | 8.6e-16 | 6.9e-16 |
| 2005 | ANLS positive CSSNMF | 10 | True | 8.6e-16 | 6.9e-16 |
| 2009 | ANLS NMF | 10 | True | 8.8e-16 | 6.3e-16 |
| 2009 | ANLS CSSNMF | 10 | True | 9.5e-16 | 8.3e-16 |
| 2009 | ANLS positive CSSNMF | 10 | True | 9.5e-16 | 8.3e-16 |
| 2012 | ANLS NMF | 10 | True | 9.4e-16 | 7e-16 |
| 2012 | ANLS CSSNMF | 10 | True | 9.9e-16 | 1.2e-15 |
| 2012 | ANLS positive CSSNMF | 10 | True | 9.9e-16 | 1.2e-15 |
| 2014 | ANLS NMF | 10 | True | 9.9e-16 | 6.2e-16 |
| 2014 | ANLS CSSNMF | 10 | True | 8.9e-16 | 6.9e-16 |
| 2014 | ANLS positive CSSNMF | 10 | True | 8.9e-16 | 6.9e-16 |

61 of 72 validation configurations passed the eligibility checks. Failures, if any, remain recorded in validation_candidates.json rather than silently disappearing.

Completed audited fits were retained while batching was optimized. Hard remaining configurations were given a 90-second per-fit budget; a timeout is recorded as a compute-budget failure, not proof of mathematical nonconvergence or poor predictive performance. Thus this is a comparison of numerically eligible settings under the recorded budget, not an exhaustive optimum over all possible CSSNMF settings.

### Tighter tolerance and seed sensitivity

The chosen topic count and lambda are held fixed. A seed-42 refit at tolerance 1e-7 checks the objective stopping threshold; seeds 17 and 23 probe sensitivity to the warm initialization. They do not select a better model using evaluation revenue.

| Window | Seed | Tolerance | Converged | MAE | Mean prediction change | Mean matched topic cosine | Mean shared top ten words |
|---|---:|---:|---|---:|---:|---:|---:|
| 2005-2008 | 42 | 1e-07 | True | 2.232076 | 0.000000 | 1.0000 | 10.00 |
| 2005-2008 | 17 | 1e-06 | True | 2.238004 | 0.189723 | 0.8919 | 7.70 |
| 2005-2008 | 23 | 1e-06 | True | 2.238132 | 0.083099 | 0.8884 | 8.00 |
| 2009-2011 | 42 | 1e-07 | True | 2.439899 | 0.000000 | 1.0000 | 10.00 |
| 2009-2011 | 17 | 1e-06 | True | 2.424689 | 0.196981 | 0.9472 | 8.70 |
| 2009-2011 | 23 | 1e-06 | True | 2.439935 | 0.000330 | 1.0000 | 10.00 |
| 2012-2013 | 42 | 1e-07 | True | 2.645372 | 0.000000 | 1.0000 | 10.00 |
| 2012-2013 | 17 | 1e-06 | True | 2.675385 | 0.161427 | 0.8851 | 7.80 |
| 2012-2013 | 23 | 1e-06 | True | 2.690604 | 0.209268 | 0.8272 | 6.95 |
| 2014-2016 | 42 | 1e-07 | True | 2.384700 | 0.000000 | 1.0000 | 10.00 |
| 2014-2016 | 17 | 1e-06 | True | 2.365935 | 0.105809 | 0.9342 | 8.70 |
| 2014-2016 | 23 | 1e-06 | True | 2.390584 | 0.169704 | 0.8298 | 6.85 |

## Learned topics

The latest window uses 20 topics and lambda 0.0001. The table orders topics by absolute model contribution per one training-set standard deviation of text-inferred weight. These are signed regression associations holding other weights fixed, not causal revenue effects. Representative titles are the closest training overviews to each topic direction.

| Topic | Highest weight words | Contribution per weight SD | Representative training films |
|---|---|---:|---|
| 20 | earth, evil, group, planet, mission, crew, stop, save, alien, secret | +0.7313 | Hellboy II: The Golden Army; Star Trek IV: The Voyage Home |
| 14 | film, movie, directed, documentary, based, star, director, novel, classic, follows | -0.4073 | Shikshanachya Aaicha Gho; Vaali |
| 16 | team, coach, football, league, basketball, game, player, college, baseball, players | +0.1971 | Slap Shot; We Are Marshall |
| 12 | old, year, girl, boy, home, troubled, day, parents, age, discovers | -0.1289 | Bad Grandpa; Hard Candy |
| 7 | wife, murder, police, cop, job, detective, drug, ex, crime, jack | +0.1283 | Pineapple Express; Laura |
| 4 | school, high, students, teacher, girl, student, seniors, popular, summer, class | +0.1035 | 21 Jump Street; 10 Years |
| 17 | father, son, mother, daughter, years, death, brother, dying, single, king | -0.1033 | When Did You Last See Your Father?; Jane Austen's Mafia! |
| 18 | friends, best, friend, lives, night, wedding, time, college, men, party | -0.0990 | No Strings Attached; The Romantics |
| 15 | young, woman, husband, boy, help, tries, discovers, finds, girl, mysterious | -0.0987 | The Horseman on the Roof; The Age of Innocence |
| 1 | family, home, house, children, lives, things, vacation, parents, comes, dysfunctional | +0.0893 | Amityville II: The Possession; Sinister |
| 6 | love, falls, fall, meets, beautiful, girl, relationship, triangle, daughter, finds | -0.0840 | The Painted Veil; Aasai |
| 3 | new, york, city, apartment, big, streets, orleans, discovers, moves, series | +0.0787 | Serpico; New Year's Eve |
| 2 | world, ii, save, boy, children, follows, takes, journey, finds, kids | +0.0703 | Cool World; Charlie and the Chocolate Factory |
| 19 | killer, serial, agent, fbi, victims, detective, game, killers, victim, murders | +0.0649 | Kalifornia; Surveillance |
| 9 | man, comes, hit, chance, black, mistaken, called, young, women, crash | -0.0562 | Bounce; Man's Best Friend |
| 13 | war, american, ii, vietnam, soldiers, civil, army, japanese, british, soldier | -0.0219 | We Were Soldiers; The Great Raid |
| 10 | life, death, career, real, turned, star, live, day, just, upside | -0.0217 | Raising Helen; Up |
| 5 | angeles, los, day, gang, lives, girlfriend, city, looking, brother, bomb | -0.0207 | Street Knight; She's Out of Control |
| 8 | town, small, sheriff, texas, people, named, local, big, way, florida | -0.0046 | The Trouble with Harry; Blazing Saddles |
| 11 | story, true, based, tells, novel, told, friendship, drama, set, writer | +0.0020 | Ten Canoes; The Wrong Man |

### Interpretation of the topic patterns

The latest dictionary separates recognizable narrative or format groups: science fiction and missions; sports and teams; school settings; romance; war; crime and serial killers; and film or documentary descriptions. It also contains broad mixtures such as family and home language, or generic life and story language. Not every component is a clean narrative theme.

In this fitted regression, science-fiction and mission language has the largest positive contribution per weight standard deviation, followed by sports. Film and documentary wording has the largest negative contribution. This is consistent with commercial-scale or format cues in descriptions; it does not show that changing a story theme would change revenue. Coefficients also condition on the other correlated topic weights.

Comparing the selected latest dictionary with an unsupervised fit at the same topic count gives mean matched cosine 0.999835 and mean shared top-ten words 9.90. The dictionaries are almost identical. The modest supervised gain therefore accompanies changes in fitted weights and regression, rather than clearly new word themes.

The seed checks show that some components match closely while a few do not. The latest-window mean matched cosine ranges from about 0.83 to 0.93 across alternative warm starts, with individual matches much weaker. These results support broad descriptive themes more than precise, uniquely identified topic effects.


### Training weights versus recoverable text weights

| Latest-window fit | Lambda | Training MAE using supervised weights | Training MAE using inferred weights | Mean prediction gap | Evaluation MAE |
|---|---:|---:|---:|---:|---:|
| Validation selected | 0.0001 | 2.01531 | 2.08874 | 0.07346 | 2.38470 |
| Matched unsupervised | 0 | 2.06735 | 2.06735 | 0.00000 | 2.42499 |
| Strong supervision diagnostic | 1 | 0.00009 | 5.09298 | 5.09289 | 5.24981 |

The strong-supervision fit is a diagnostic fixed in advance, not a model chosen by evaluation performance. A large gap explains why near-perfect training regression can coexist with poor new-film predictions.

## Where embeddings help and hurt

Embeddings improve absolute error on 52.99% of evaluation films. The median per-film change is -0.086413 log units. Improvements are not universal.

The following groups are descriptive, overlap, and were examined after fitting. Text-defined groups are based on literal words in the descriptions; revenue-defined bins are label audits, not future prediction features.

| Slice | Films | Embedding change in MAE | 95% interval |
|---|---:|---:|---|
| documentary | 56 | -0.801850 | [-1.131376, -0.462724] |
| war | 128 | -0.103748 | [-0.295519, +0.073753] |
| crime | 50 | -0.093653 | [-0.426521, +0.239126] |
| love | 214 | +0.047083 | [-0.107020, +0.192455] |
| family | 298 | +0.016049 | [-0.101994, +0.127153] |
| teen | 87 | -0.154017 | [-0.408196, +0.110107] |
| recorded revenue above 10000 | 2713 | -0.060706 | [-0.099788, -0.021943] |

Documentary descriptions are a supported example of lower error, but their revenue distribution also differs from other films. This association does not isolate a documentary-word effect. The improvement remaining above recorded revenue 10,000 shows that the 93 smallest labels do not explain the entire aggregate gain. No models were retrained for that label sensitivity.

### Error changes by observed revenue

These bins use evaluation outcomes only to describe errors after fitting. They are not features or groups known from the description alone.

| Recorded revenue bin | Films | Baseline MAE | Embedding MAE | Change |
|---|---:|---:|---:|---:|
| (-0.001, 10000.0] | 93 | 10.2567 | 9.1055 | -1.1512 |
| (10000.0, 1000000.0] | 497 | 4.9657 | 3.9142 | -1.0515 |
| (1000000.0, 10000000.0] | 502 | 1.7340 | 1.2046 | -0.5294 |
| (10000000.0, 100000000.0] | 1010 | 0.7543 | 1.3481 | +0.5938 |
| (100000000.0, inf] | 704 | 2.5187 | 2.5527 | +0.0340 |

### Film examples

These examples were selected for large error changes and should not be read as typical films. Revenue units are the source recorded units, with uncertain currency and market scope.

| Film | Recorded revenue | Embedding prediction | Baseline absolute log error | Embedding absolute log error | Change |
|---|---:|---:|---:|---:|---:|
| Glen Campbell: I'll Be Me | 365,522 | 602,168 | 4.018 | 0.499 | -3.518 |
| Eden | 65,460 | 696,303 | 5.738 | 2.364 | -3.373 |
| Miral | 852,336 | 1,324,648 | 3.161 | 0.441 | -2.720 |
| The Nice Guys | 62,788,218 | 625,499 | 1.129 | 4.609 | +3.480 |
| Don't Breathe | 157,100,845 | 883,914 | 2.046 | 5.180 | +3.135 |
| Magic Mike | 167,221,571 | 2,538,783 | 2.106 | 4.188 | +2.081 |

The documentary and independent-film examples receive lower predictions, helping when recorded receipts are small. The same tendency hurts commercially successful films whose descriptions resemble smaller productions. Duniyadari, one extreme helped example, has recorded revenue 3; it is flagged as a questionable source label and is not used as a substantive success story.

### Local word deletion sensitivity

Deleting one word and reencoding measures a local change in the model output, not a causal effect or an additive attribution. It can alter grammar and meaning. Original reencoded predictions are checked against the evaluation cache.

| Film | Deleted word | Change in predicted log revenue |
|---|---|---:|
| Glen Campbell: I'll Be Me | documentary | +0.442456 |
| Miral | drama | +0.372102 |
| Don't Breathe | teens | +0.608849 |
| Don't Breathe | blind | +0.678020 |
| The Nice Guys | private | +0.775112 |
| The Nice Guys | conspiracy | -0.518616 |
| Eden | Paul | -0.791248 |

The model responds to narrative and format cues, but also to names and context. These perturbations suggest candidate associations rather than a complete explanation of its 384-dimensional representation.

## Baseline checks and limits

| Model | Log MAE | Change versus validated constant | 95% interval |
|---|---:|---:|---|
| Embedding | 2.336271 | -0.107682 | [-0.159100, -0.057523] |
| TF-IDF | 2.411545 | -0.032408 | [-0.081506, +0.016849] |
| Training mean | 2.506680 | +0.062728 | [+0.023699, +0.102349] |
| Training median | 2.433119 | -0.010834 | [-0.032813, +0.011893] |
| Unsupervised NMF ridge | 2.419114 | -0.024839 | [-0.068972, +0.016942] |
| Validated constant | 2.443953 | +0.000000 | [+0.000000, +0.000000] |

The extra constant baseline selects a training-revenue quantile from 0.10 to 0.90 in steps of 0.05 using only the same earlier validation windows. It is a diagnostic added after the original runs; it does not create a new untouched holdout. Embeddings outperform both it and the training mean, so the result is not explained simply by replacing the median with a lower constant.

All comparisons remain exploratory: release windows were already inspected, subgroup checks are post hoc and overlapping, and bootstrap intervals condition on observed years and fitted models. The selected revenue-positive sample and uncertain revenue provenance limit generalization. Metadata availability is not an eligibility restriction. No metadata is used as a predictor. Encoder pretraining is not temporally audited.

## Reproduction and evidence

Run each ANLS window with python -m experiments.reliable_topics --window YEAR --output outputs/anls_YEAR. Candidate records allow resuming completed validation settings. Then run experiments.audit_anls_gap, experiments.embedding_examples, experiments.check_constants, experiments.text_slices, experiments.occlude_embeddings with the encoder environment, and experiments.interpret_results.

Saved evidence includes all candidate validation diagnostics, selected dictionaries, inferred movie-topic weights, per-film errors, topic words and representative titles, seed and tolerance refits, word-deletion changes, and paired summaries. The new comparison is under outputs/text_interpretation/. Earlier provisional results are retained separately rather than overwritten.

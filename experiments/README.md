# Movie revenue experiments

The scripts extend the two notebooks with ridge tuning, supervised topics, and checks of where descriptions help. The latest comparison uses descriptions alone. The earlier metadata comparison is kept separately.

## Setup

Run commands from the repository root after installing the environment described in the main README. The experiments use NumPy, SciPy, pandas, scikit-learn, matplotlib, and threadpoolctl. The recorded runs used Python 3.11.9; the original Poetry environment specifies Python 3.14. Manifests record the environment used for each run.

Build the corpus with `python notebooks/corpus.py`. By default, scripts read `~/datasets/nlp-movie-revenue/derived/movie_corpus.csv`, matching the corpus builder. Set `MOVIE_DATA_DIR` to change the data directory, or pass `--corpus` explicitly. Scripts that need titles also accept `--raw` for the original metadata CSV. The metadata experiment runner requires an explicit `--corpus`.

```powershell
python -m unittest discover -s experiments -p 'test_*.py'
```

Frozen embeddings are optional. Install the encoder in the interpreter used to run the scripts, then create the cache:

```powershell
python -m pip install 'sentence-transformers==5.2.3'
python -m experiments.encode --corpus ../data/movie_corpus.csv --output outputs/minilm_embeddings.npz
```

The encoder uses all-MiniLM-L6-v2 at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Long descriptions are split into tokenizer windows and pooled as in the original notebook. The first encoding run downloads the model.

## Description-only prediction

This cohort includes every cleaned film with positive revenue and a valid release date. It does not require company or CPI coverage. Dates define the splits; no metadata enters a predictor. The reference predicts the median training log revenue.

```powershell
python -m experiments.text_only --track ridge --output outputs/text_only_ridge

# Include embeddings in the ridge comparison used by the reports.
python -m experiments.text_only --track ridge --embeddings outputs/minilm_embeddings.npz --output outputs/text_only_ridge
python -m experiments.text_only --track cssnmf --output outputs/text_only_cssnmf
python -m experiments.report_text_only
```

Ridge tunes TF-IDF and embedding penalties over 0.001, 0.01, 0.1, 1, 10, 100, 1000. Unsupervised NMF also searches 5, 10, 20 topics. The projected CSSNMF search uses those topic counts and supervision weights 0, 0.0001, 0.001, 0.01, 0.1, 1, with no metadata or coefficient penalty. Its objective is:

    [ ||X-WH||_F^2 + lambda ||y-b-W theta||^2 ] / n

Topic weights and dictionaries are nonnegative, dictionary rows sum to one, and regression coefficients are signed. Prediction infers topic weights from text without revenue labels. Lambda zero competes with positive values. The projected solver is retained for comparison; its earlier fits hit their iteration limit.

## ANLS topics and interpretation

`cssnmf_anls.py` uses alternating NNLS and unpenalized regression following the block updates in [Lindstrom et al. (2023)](https://doi.org/10.3390/a16040187). Its warm NMF initialization differs from the paper. NNLS blocks are checked against complementary optimality residuals and independent SciPy solutions.

Run each evaluation window separately:

```powershell
python -m experiments.reliable_topics --window 2005 --output outputs/anls_2005
python -m experiments.reliable_topics --window 2009 --output outputs/anls_2009
python -m experiments.reliable_topics --window 2012 --output outputs/anls_2012
python -m experiments.reliable_topics --window 2014 --output outputs/anls_2014
python -m experiments.audit_anls_gap
python -m experiments.embedding_examples
python -m experiments.check_constants
python -m experiments.text_slices
python -m experiments.occlude_embeddings
python -m experiments.interpret_results
```

The interpretation steps expect the complete ridge run with embeddings. Word deletion also needs the encoder cached locally. These steps save topic words, representative films, seed and tolerance checks, constant-baseline comparisons, text slices, and word-deletion changes. Deleting a word measures prediction sensitivity; it is not a causal or additive attribution.

ANLS selection uses only converged validation fits. Each new validation fit has a 90-second limit; outer fits and robustness checks have 600 seconds. Completed candidate records are reused when resuming. Use a new output directory when changing the corpus, grid, or solver settings. A timeout is a compute limit, not evidence of poor predictive performance or mathematical nonconvergence.

## Incremental value beyond metadata

These earlier experiments retain the company-listed cohort and CPI coverage restriction from the notebook. Controls include release timing, runtime, genre, collection membership, and pooled production companies.

```powershell
python -m experiments.run --track ridge --corpus ../data/movie_corpus.csv --embeddings outputs/minilm_embeddings.npz --output outputs/ridge_with_embeddings
python -m experiments.run --track cssnmf --corpus ../data/movie_corpus.csv --output outputs/cssnmf_initial
python -m experiments.run --track cssnmf --corpus ../data/movie_corpus.csv --output outputs/cssnmf_weak --supervision 0 0.0001 0.001 0.01
python -m experiments.diagnose_cssnmf --selections outputs/cssnmf_initial/selection.json outputs/cssnmf_weak/selection.json
python -m experiments.check_cssnmf_tolerance
python -m experiments.report
```

Ridge searches alpha 0.01, 0.1, 1, 10, 100, 1000 and text-block weights 0.1, 1, 10. Controls-only alpha is selected separately. The NMF ridge comparison uses five topics. CSSNMF searches 5 and 10 topics and inherits the selected controls-only alpha. Its metadata-aware objective adds `C beta` to the revenue regression and an alpha penalty on the regression coefficients. This extends the paper's objective.

## Evaluation and saved results

All tracks use evaluation windows 2005–2008, 2009–2011, 2012–2013, and 2014–2016. For each window, selection uses the two preceding three-year validation windows. Every vocabulary, topic model, imputer, scaler, and company-pooling rule is fitted on the corresponding earlier training films. Exact normalized overview matches are excluded from training. Selection minimizes pooled validation-film log MAE.

Each run saves predictions, candidate scores, selected settings, and a manifest under `outputs/`. Topic runs also save numerical diagnostics. Paired intervals use 2,000 film bootstraps within release year. They condition on fitted models and observed years and do not include model-selection uncertainty. The release windows were already inspected, so these remain exploratory comparisons.

Reports are written to `reports/`; per-film outputs, model caches, data, and virtual environments stay out of Git. The report generators expect all four windows and the output directory names shown above. `merge_text_only_folds` combines separately run projected CSSNMF windows using `--sources` and `--output`. `--window` runs one window, and `--help` lists each runner's options.

## November 28 follow-up

`followup.py` compares richer word TF-IDF features, standardized embedding ridge, median regression, description-style features, three text ablations, and shallow boosted trees. The candidate grids are fixed in the script. Each task uses the same chronological selection and saves all candidate scores separately. The report compares identical evaluation films against the original embedding ridge and training median.

```powershell
python -m experiments.followup --task lexical --corpus ../data/movie_corpus.csv
python -m experiments.followup --task median --corpus ../data/movie_corpus.csv
python -m experiments.followup --task style --corpus ../data/movie_corpus.csv

# Local model resources for the fixed NLTK person recognizer.
python -m nltk.downloader -d outputs/followup_2026_11_28/nltk_data averaged_perceptron_tagger_eng maxent_ne_chunker_tab words punkt_tab
python -m experiments.text_variants --stage prepare --corpus ../data/movie_corpus.csv --nltk-data outputs/followup_2026_11_28/nltk_data

# Use the interpreter with sentence-transformers installed and MiniLM cached.
python -m experiments.text_variants --stage encode --corpus ../data/movie_corpus.csv
python -m experiments.followup --task ablations --corpus ../data/movie_corpus.csv
python -m experiments.followup --task nonlinear --corpus ../data/movie_corpus.csv
python -m experiments.report_followup
```

Each text variant has an original-embedding control fitted to the same permitted training films. Exact transformed duplicates are excluded from training. The fixed name recognizer has false positives and misses or partially masks some names; removing boilerplate sentences can remove plot information too. The ablations measure sensitivity to these particular transformations.

Use a fresh `--output` root when changing preprocessing, data, or model settings. NER preparation can resume its cached person spans only when its preparation manifest matches. The recorded run uses NLTK 3.10.4 and sentence-transformers 5.2.3; manifests include model revision, resource hashes, and a check against the original embedding cache. The optional manually reviewed entity sample is saved with local outputs. Task prompts are local-only and excluded from Git.

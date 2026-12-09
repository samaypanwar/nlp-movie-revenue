# Predicting movie revenue from plot descriptions

We tested whether a movie's plot description contains enough information to help predict its recorded revenue. We compared word features, topic models, and sentence embeddings, then checked whether text still helped when we included film metadata.

## Data and evaluation

The project uses the [Kaggle movie metadata dataset](https://www.kaggle.com/datasets/sibamsamanta07/movies-dataset-45k-films-with-budget-and-revenue). Cleaning the 45,466 source rows left 32,105 English-original-language films with usable descriptions. Of these, 6,348 had positive recorded revenue and a valid release date.

We predicted the natural log of revenue because revenues vary widely across films. Models trained on earlier releases and were evaluated on 2,806 films across four periods: 2005-2008, 2009-2011, 2012-2013, and 2014-2016. Model settings were chosen using earlier validation periods. Vocabulary, topics, and scaling were fitted only on training data, and training descriptions that exactly matched evaluation descriptions were excluded.

## What we tried

- **TF-IDF with ridge regression:** We started with individual word frequencies, then tried word pairs, stop-word filtering, and different term-frequency weights.
- **Topic models:** We used nonnegative matrix factorization (NMF) to summarize common themes and predict revenue from topic weights. We also tried continuous semi-supervised NMF (CSSNMF), which uses revenue labels while learning topics. The first solver reached its iteration limit, so we followed it with an alternating nonnegative least-squares solver and numerical checks.
- **Sentence embeddings:** We encoded descriptions with the frozen all-MiniLM-L6-v2 model and compared ridge regression, standardized ridge, median regression, and shallow boosted trees.
- **Text checks:** We fitted a baseline using description length and writing style. We also masked person names, removed sentences containing production or documentary wording, and tested both changes together.
- **Metadata comparison:** In a separate experiment, we added text to models using release timing, runtime, genre, collection membership, and production companies. We also checked an inflation-adjusted revenue target.

The descriptive topic analysis picked up themes such as family life, romance, war, city life, and documentaries. Some topics also reflected how descriptions were written.

## Results

The table compares models using descriptions alone on the same 2,806 evaluation films. Lower mean absolute error on log revenue is better. The baseline predicts the median training log revenue for every film.

| Model | Log MAE |
|---|---:|
| Training-median baseline | 2.4331 |
| Unigram TF-IDF + ridge | 2.4115 |
| Expanded TF-IDF + ridge | 2.3954 |
| Unsupervised NMF + ridge | 2.4191 |
| CSSNMF with alternating least squares | 2.3965 |
| Sentence embeddings + ridge | 2.3363 |
| Standardized embeddings + ridge | 2.3267 |
| Sentence embeddings + median regression | **2.2756** |
| Sentence embeddings + boosted trees | 2.3145 |
| Description length and style + ridge | 2.4861 |

Embeddings with median regression performed best among the tested methods, reducing error by **6.47%** relative to the constant baseline. Its improvement over embedding ridge was 0.0606 log MAE, with a 95% paired bootstrap interval of 0.0342 to 0.0873. Median regression changed both the loss function and the penalty, so this comparison does not isolate the effect of either choice.

Supervised topics gave a small improvement over unsupervised topics but remained behind embeddings. Expanding the word features helped only slightly. Style features did worse than the baseline, and masking names or removing boilerplate produced no clear overall change. Boosted trees did not clearly improve on embedding ridge in the paired comparison.

Text added almost nothing in the separate metadata experiment: metadata ridge scored 1.651346 log MAE, compared with 1.651339 after adding embeddings. That comparison used 2,660 films with company and CPI coverage, so its errors cannot be compared directly with the table above. We did not test median regression alongside metadata.

The descriptions contain some predictive signal, but errors remain large. These are exploratory results on release periods we had already examined. Missing revenue records, unclear currency and market coverage, and uncertainty about when descriptions and encoder training data became available limit what we can conclude about forecasting future films.

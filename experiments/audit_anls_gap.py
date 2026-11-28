"""Inspect latent supervised weights versus weights inferred from text."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from notebooks.corpus import CLEAN_PATH

from .text_only import cohort_from, prepare
from .run import split
from .cssnmf_anls import ANLSCSSNMF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', default=str(CLEAN_PATH))
    args = parser.parse_args()
    selected = json.loads(Path('outputs/anls_2014/selected.json').read_text())['ANLS CSSNMF']
    data = prepare(*split(cohort_from(pd.read_csv(args.corpus)), 2014, 2016))
    rows = []
    models = {}
    for label, k, weight in [('Validation selected', selected['topics'], selected['lambda']),
                             ('Matched unsupervised', selected['topics'], 0), ('Strong supervision diagnostic', 5, 1)]:
        model = ANLSCSSNMF(n_components=k, supervision_weight=weight, max_iter=3000, max_seconds=600).fit(data['x'], data['y'])
        models[label] = model
        supervised = model.intercept_ + model.training_weights_ @ model.topic_coef_
        inferred = model.predict(data['x'])
        rows.append(dict(model=label, topics=k, **{'lambda': weight}, iterations=model.n_iter_, converged=model.converged_,
                         training_supervised_mae=float(np.mean(abs(supervised - data['y']))),
                         training_inferred_mae=float(np.mean(abs(inferred - data['y']))),
                         prediction_gap=float(np.mean(abs(supervised - inferred))),
                         test_mae=float(np.mean(abs(model.predict(data['xt']) - data['yt']))),
                         max_abs_topic_coefficient=float(np.max(abs(model.topic_coef_)))))
    pd.DataFrame(rows).to_csv('outputs/anls_gap.csv', index=False)
    supervised = models['Validation selected'].components_
    unsupervised = models['Matched unsupervised'].components_
    similarities = (supervised / np.linalg.norm(supervised, axis=1)[:, None]) @ (unsupervised / np.linalg.norm(unsupervised, axis=1)[:, None]).T
    left, right = linear_sum_assignment(similarities, maximize=True)
    pd.DataFrame([dict(selected_topic=int(i + 1), unsupervised_topic=int(j + 1), cosine=float(similarities[i, j]),
                       top10_shared=len(set(supervised[i].argsort()[-10:]) & set(unsupervised[j].argsort()[-10:])))
                  for i, j in zip(left, right)]).to_csv('outputs/anls_topic_similarity.csv', index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()

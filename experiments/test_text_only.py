"""Primary analysis must not condition on metadata availability."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from experiments.text_only import cohort_from
from experiments.cssnmf import MetadataCSSNMF


class TextOnlyTests(unittest.TestCase):
    def test_ridge_cli_runs_without_embedding_cache(self):
        years = np.repeat(np.arange(1995, 2009), 2)
        frame = pd.DataFrame(dict(
            movie_id=np.arange(len(years)), release_year=years,
            revenue=np.arange(1, len(years) + 1) * 1000,
            overview=['family adventure story', 'crime mystery story'] * (len(years) // 2),
        ))
        # Keep the same vocabulary but distinct plots across release years.
        frame['overview'] += ' ' + frame.movie_id.astype(str)
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / 'corpus.csv'
            output = Path(directory) / 'results'
            frame.to_csv(corpus, index=False)
            result = subprocess.run([
                sys.executable, '-m', 'experiments.text_only', '--track', 'ridge',
                '--corpus', str(corpus), '--output', str(output), '--window', '2005',
                '--topics', '2', '--alphas', '1',
            ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            predictions = pd.read_csv(output / 'predictions.csv')
            self.assertEqual(set(predictions.model), {'Training median', 'TF-IDF', 'Unsupervised NMF ridge'})
            self.assertEqual(predictions.groupby('model').size().tolist(), [8, 8, 8])
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
            self.assertIsNone(manifest['arguments']['embeddings'])

    def test_primary_cohort_keeps_missing_metadata(self):
        frame = pd.DataFrame(dict(movie_id=[1, 2, 3], revenue=[10, 20, 0], release_year=[2000, 2001, 2002],
                                  overview=['one plot', 'another plot', 'third plot'],
                                  production_companies=['[]', '["1"]', '[]'], revenue_cpi_2016=[np.nan, 20, np.nan]))
        self.assertEqual(cohort_from(frame).movie_id.tolist(), [1, 2])
        self.assertEqual(cohort_from(frame, True).movie_id.tolist(), [2])

    def test_cssnmf_without_metadata_matches_unpenalized_objective(self):
        rng = np.random.default_rng(5)
        x = csr_matrix(rng.random((20, 8)))
        y = rng.normal(size=20)
        c = csr_matrix((20, 0))
        model = MetadataCSSNMF(n_components=2, alpha=0, supervision_weight=.01, max_iter=20).fit(x, c, y)
        self.assertEqual(len(model.metadata_coef_), 0)
        residual = y - model.intercept_ - model.training_weights_ @ model.topic_coef_
        loss = (np.sum((x.toarray() - model.training_weights_ @ model.components_)**2) + .01 * np.sum(residual**2)) / 20
        self.assertAlmostEqual(loss, model.objective_history_[-1], places=9)
        self.assertTrue(np.isfinite(model.predict(x, c)).all())


if __name__ == '__main__':
    unittest.main()

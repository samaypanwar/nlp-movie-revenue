"""Small behavioral checks; run python -m unittest discover -s experiments."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from experiments.ridge_track import RidgeFold, fit_ridge, search_ridge


class RidgeTrackTests(unittest.TestCase):
    def test_search_uses_pooled_film_mae(self):
        folds = [RidgeFold(csr_matrix([[0], [0]]), csr_matrix([[0]]),
                           [0, 0], [10]),
                 RidgeFold(csr_matrix([[0], [0]]), csr_matrix([[0], [0], [0]]),
                           [0, 0], [0, 0, 0])]
        result = search_ridge(folds, alphas=[1], plot_weights=[0.1, 1, 10])
        self.assertAlmostEqual(result.mean_mae, 2.5)
        self.assertEqual(len(result.candidates), 1)

    def test_plot_signal_and_selected_refit(self):
        train = np.arange(20, dtype=float).reshape(-1, 1)
        validation = np.arange(20, 25, dtype=float).reshape(-1, 1)
        fold = RidgeFold(csr_matrix((20, 1)), csr_matrix((5, 1)),
                         train[:, 0] * 3, validation[:, 0] * 3, train, validation)
        result = search_ridge([fold], alphas=[0.01, 10000], plot_weights=[1])
        self.assertEqual(result.alpha, 0.01)
        model = fit_ridge(fold.train_metadata, fold.train_target, alpha=result.alpha,
                          plot=fold.train_plot, plot_weight=result.plot_weight)
        self.assertLess(np.abs(model.predict(fold.validation_metadata, validation)
                               - fold.validation_target).mean(), 0.01)
        with self.assertRaises(ValueError):
            model.predict(fold.validation_metadata)

    def test_mismatched_plot_presence_is_rejected(self):
        fold = RidgeFold(np.zeros((2, 1)), np.zeros((1, 1)), [0, 1], [2],
                         np.zeros((2, 1)), None)
        with self.assertRaises(ValueError):
            search_ridge([fold])


if __name__ == '__main__':
    unittest.main()

"""Small synthetic checks of the experimental optimizer's invariants."""

import unittest
import numpy as np
from scipy import sparse
from scipy.optimize import nnls
from experiments.cssnmf import MetadataCSSNMF


class CSSNMFTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.X = sparse.csr_matrix(rng.gamma(1., 1., (35, 12)))
        self.C = sparse.csr_matrix(rng.normal(size=(35, 2)))
        self.y = np.asarray(self.C[:, 0].toarray()).ravel() + self.X.toarray()[:, 0]

    def test_monotonic_constrained_and_target_free_prediction(self):
        model = MetadataCSSNMF(n_components=3, max_iter=30, tol=1e-7).fit(self.X, self.C, self.y)
        self.assertTrue(np.all(np.diff(model.objective_history_) <= 1e-10))
        np.testing.assert_allclose(model.components_.sum(axis=1), 1.)
        self.assertTrue(np.all(model.components_ >= 0))
        self.assertTrue(np.all(model.training_weights_ >= 0))
        residual = (self.y - model.intercept_ - self.C @ model.metadata_coef_
                    - model.training_weights_ @ model.topic_coef_)
        reconstructed = model.training_weights_ @ model.components_
        expected = (np.sum((self.X.toarray() - reconstructed) ** 2)
                    + model.supervision_weight * (residual @ residual
                    + model.alpha * (model.metadata_coef_ @ model.metadata_coef_
                                     + model.topic_coef_ @ model.topic_coef_))) / len(self.y)
        self.assertAlmostEqual(model.objective_history_[-1], expected, places=9)
        prediction = model.predict(self.X[:4], self.C[:4])
        self.assertEqual(prediction.shape, (4,))
        self.assertTrue(np.all(np.isfinite(prediction)))
        # Prediction must depend only on frozen dictionary, coefficients and inputs.
        model.training_weights_[:] = 1000
        np.testing.assert_allclose(prediction, model.predict(self.X[:4], self.C[:4]))
        np.testing.assert_allclose(model.transform(sparse.csr_matrix((1, 12))), 0.)

    def test_zero_supervision_dictionary_independent_of_labels(self):
        first = MetadataCSSNMF(n_components=3, supervision_weight=0, max_iter=15).fit(self.X, self.C, self.y)
        second = MetadataCSSNMF(n_components=3, supervision_weight=0, max_iter=15).fit(self.X, self.C, -self.y)
        np.testing.assert_allclose(first.components_, second.components_)

    def test_supervision_changes_dictionary(self):
        plain = MetadataCSSNMF(n_components=3, supervision_weight=0, max_iter=20).fit(self.X, self.C, self.y)
        supervised = MetadataCSSNMF(n_components=3, supervision_weight=10, max_iter=20).fit(self.X, self.C, self.y)
        self.assertGreater(np.linalg.norm(plain.components_ - supervised.components_), 1e-5)

    def test_inference_matches_independent_nnls(self):
        model = MetadataCSSNMF(n_components=3, max_iter=20,
                               inference_max_iter=5000, tol=1e-9).fit(self.X, self.C, self.y)
        weights = model.transform(self.X[:5])
        reference = np.array([nnls(model.components_.T, row)[0]
                              for row in self.X[:5].toarray()])
        np.testing.assert_allclose(weights, reference, atol=1e-5)
        self.assertTrue(model.last_inference_converged_)
        self.assertLess(model.last_inference_relative_step_, 1e-9)


if __name__ == '__main__':
    unittest.main()

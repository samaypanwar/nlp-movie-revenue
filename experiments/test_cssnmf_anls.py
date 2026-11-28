import unittest
import numpy as np
from scipy.optimize import nnls
from scipy.sparse import csr_matrix
from experiments.cssnmf_anls import ANLSCSSNMF, nnls_many


class ANLSTests(unittest.TestCase):
    def test_batched_nnls_matches_independent_solver(self):
        rng = np.random.default_rng(4)
        a = rng.normal(size=(30, 6))
        b = rng.normal(size=(30, 50))
        result, info = nnls_many(a.T @ a, a.T @ b)
        expected = np.column_stack([nnls(a, row)[0] for row in b.T])
        np.testing.assert_allclose(result, expected, atol=1e-7)
        self.assertLess(info['kkt'], 1e-7)

    def test_normalization_preserves_reconstruction_and_predictions(self):
        rng = np.random.default_rng(3)
        w = rng.random((10, 3))
        h = rng.random((3, 8))
        theta = rng.normal(size=3)
        ww, hh, tt = ANLSCSSNMF.normalize(w, h, theta)
        np.testing.assert_allclose(w @ h, ww @ hh)
        np.testing.assert_allclose(w @ theta, ww @ tt)
        np.testing.assert_allclose(hh.sum(axis=1), 1)

    def test_nnls_is_invariant_to_predictor_units(self):
        rng = np.random.default_rng(18)
        a = rng.normal(size=(40, 5))
        b = rng.normal(size=(40, 12))
        units = np.array([.001, .1, 1, 10, 1000])
        scaled = a * units
        result, _ = nnls_many(scaled.T @ scaled, scaled.T @ b)
        expected = np.column_stack([nnls(a, row)[0] for row in b.T])
        np.testing.assert_allclose(result * units[:, None], expected, atol=1e-6)

    def test_zero_lambda_topics_are_independent_of_revenue(self):
        rng = np.random.default_rng(20)
        x = csr_matrix(rng.random((30, 10)))
        y = rng.normal(size=30)
        a = ANLSCSSNMF(n_components=3, supervision_weight=0, max_iter=30).fit(x, y)
        b = ANLSCSSNMF(n_components=3, supervision_weight=0, max_iter=30).fit(x, -y)
        np.testing.assert_allclose(a.components_, b.components_)

    def test_rank_deficient_nnls_has_correct_reconstruction(self):
        rng = np.random.default_rng(21)
        base = rng.random((30, 3))
        a = np.column_stack([base, base[:, 0], np.zeros(30)])
        b = rng.random((30, 6))
        result, info = nnls_many(a.T @ a, a.T @ b)
        reference = np.column_stack([nnls(a, row)[0] for row in b.T])
        np.testing.assert_allclose(a @ result, a @ reference, atol=1e-6)
        self.assertLess(info['kkt'], 1e-7)

    def test_training_objective_and_target_free_inference(self):
        rng = np.random.default_rng(8)
        x = csr_matrix(rng.random((40, 15)))
        y = rng.normal(size=40)
        model = ANLSCSSNMF(n_components=3, supervision_weight=.1, max_iter=100).fit(x, y)
        self.assertTrue((np.diff(model.objective_history_) < 1e-8).all())
        expected = (np.sum((x.toarray() - model.training_weights_ @ model.components_)**2)
                    + .1 * np.sum((y - model.intercept_ - model.training_weights_ @ model.topic_coef_)**2)) / 40
        self.assertAlmostEqual(expected, model.objective_history_[-1], places=9)
        prediction = model.predict(x)
        model.training_weights_[:] = 1000
        np.testing.assert_allclose(prediction, model.predict(x))
        independent = np.array([nnls(model.components_.T, row)[0] for row in x.toarray()])
        np.testing.assert_allclose(model.transform(x), independent, atol=1e-6)


if __name__ == '__main__':
    unittest.main()

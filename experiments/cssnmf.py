"""Experimental metadata-aware continuous supervised NMF.

Minimizes (||X-WH||_F² + lambda * (||y-b-C beta-W theta||²
+ alpha * ||[beta, theta]||²)) / n, W >= 0, H >= 0, H 1 = 1.
The simplex constraint fixes topic scale. Unlike the published CSSNMF model,
this variant includes metadata and penalizes signed regression coefficients.
Projected block gradient steps use backtracking; regression uses sparse LSQR.
Neither fitting nor inference constructs the dense document-word residual.
Training topic weights are supervised; prediction infers weights from text only.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.decomposition import NMF
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_array, check_is_fitted


def _simplex_rows(values):
    ordered = np.sort(values, axis=1)[:, ::-1]
    shifted = np.cumsum(ordered, axis=1) - 1
    index = np.arange(1, values.shape[1] + 1)
    count = np.sum(ordered - shifted / index > 0, axis=1)
    threshold = shifted[np.arange(len(values)), count - 1] / count
    return np.maximum(values - threshold[:, None], 0)


class MetadataCSSNMF(BaseEstimator):
    def __init__(self, n_components=5, supervision_weight=1., alpha=1.,
                 max_iter=100, random_state=42, tol=1e-4,
                 inference_max_iter=300):
        self.n_components = n_components
        self.supervision_weight = supervision_weight
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.tol = tol
        self.inference_max_iter = inference_max_iter

    def _inputs(self, X, C):
        X = check_array(X, accept_sparse='csr', dtype=float, ensure_non_negative=True)
        C = check_array(C, accept_sparse='csr', dtype=float, ensure_min_features=0)
        if X.shape[0] != C.shape[0]:
            raise ValueError('Text and metadata must have equal row counts')
        return sparse.csr_matrix(X), sparse.csr_matrix(C)

    def _regress(self, C, W, y):
        design = sparse.hstack([np.ones((len(y), 1)), C, W], format='csr')
        penalty = sparse.diags(np.r_[0., np.full(design.shape[1] - 1,
                                                 np.sqrt(self.alpha))])
        return lsqr(sparse.vstack([design, penalty], format='csr'),
                    np.r_[y, np.zeros(design.shape[1])],
                    atol=1e-10, btol=1e-10, iter_lim=2000)[0]

    def fit(self, X, C, y):
        if (self.supervision_weight < 0 or self.alpha < 0 or self.max_iter < 1
                or self.inference_max_iter < 1 or self.tol <= 0):
            raise ValueError('Weights must be nonnegative and iteration limits/tol positive')
        X, C = self._inputs(X, C)
        y = check_array(y, ensure_2d=False, dtype=float)
        if y.ndim != 1 or len(y) != X.shape[0]:
            raise ValueError('y must contain one target per row')
        self.n_features_in_, self.n_metadata_features_ = X.shape[1], C.shape[1]
        initializer = NMF(n_components=self.n_components, init='random',
                          random_state=self.random_state, max_iter=100,
                          tol=1e-3)
        W = initializer.fit_transform(X)
        H = initializer.components_.copy()
        scale = H.sum(axis=1)
        # Empty topics are assigned a valid simplex row, retaining zero weights.
        H[scale == 0] = 1. / X.shape[1]
        W *= scale
        H[scale > 0] /= scale[scale > 0, None]
        coefficient = self._regress(C, W, y)
        n = len(y)
        x_squared = float(X.multiply(X).sum())
        lam = self.supervision_weight

        def objective(A, B, coef):
            reconstruction = (x_squared - 2 * np.sum(A * (X @ B.T))
                              + np.sum((A.T @ A) * (B @ B.T)))
            residual = y - coef[0] - C @ coef[1:1 + C.shape[1]] - A @ coef[-self.n_components:]
            return (reconstruction + lam * (residual @ residual
                    + self.alpha * (coef[1:] @ coef[1:]))) / n

        current = objective(W, H, coefficient)
        self.objective_history_ = [float(current)]
        self.convergence_ = False
        for iteration in range(self.max_iter):
            previous = current
            theta = coefficient[-self.n_components:]
            residual = W @ theta + coefficient[0] + C @ coefficient[1:1 + C.shape[1]] - y
            gradient = 2 * (W @ (H @ H.T) - X @ H.T
                            + lam * residual[:, None] * theta) / n
            step = n / max(2 * (np.linalg.norm(H @ H.T, 2)
                                + lam * (theta @ theta)), 1e-12)
            for _ in range(40):
                candidate = np.maximum(W - step * gradient, 0)
                value = objective(candidate, H, coefficient)
                if value <= current:
                    W, current = candidate, value
                    break
                step *= .5
            gram = W.T @ W
            gradient = 2 * (gram @ H - np.asarray(X.T @ W).T) / n
            step = n / max(2 * np.linalg.norm(gram, 2), 1e-12)
            for _ in range(40):
                candidate = _simplex_rows(H - step * gradient)
                value = objective(W, candidate, coefficient)
                if value <= current:
                    H, current = candidate, value
                    break
                step *= .5
            candidate = self._regress(C, W, y)
            value = objective(W, H, candidate)
            if value <= current:
                coefficient, current = candidate, value
            self.objective_history_.append(float(current))
            if previous - current <= self.tol * max(1., abs(previous)):
                self.convergence_ = True
                break
        self.n_iter_ = iteration + 1
        self.components_, self.training_weights_ = H, W
        self.intercept_ = coefficient[0]
        self.metadata_coef_ = coefficient[1:1 + C.shape[1]]
        self.topic_coef_ = coefficient[-self.n_components:]
        return self

    def transform(self, X):
        """Infer nonnegative weights with the frozen dictionary, without targets."""
        check_is_fitted(self, 'components_')
        X = sparse.csr_matrix(check_array(X, accept_sparse='csr', dtype=float,
                                          ensure_non_negative=True))
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Text feature count differs from training')
        H = self.components_
        gram, cross = H @ H.T, X @ H.T
        W = np.maximum(cross / np.maximum(np.diag(gram), 1e-12), 0)
        step = 1. / max(np.linalg.norm(gram, 2), 1e-12)
        self.last_inference_converged_ = False
        for iteration in range(self.inference_max_iter):
            updated = np.maximum(W - step * (W @ gram - cross), 0)
            if np.linalg.norm(updated - W) <= self.tol * max(1., np.linalg.norm(W)):
                W = updated
                self.last_inference_converged_ = True
                break
            W = updated
        self.last_inference_n_iter_ = iteration + 1
        # A scale-free optimality diagnostic: zero at a nonnegative LS solution.
        projected_step = W - np.maximum(W - step * (W @ gram - cross), 0)
        self.last_inference_relative_step_ = float(
            np.linalg.norm(projected_step) / max(1., np.linalg.norm(W)))
        return W

    def predict(self, X, C):
        check_is_fitted(self, 'components_')
        X, C = self._inputs(X, C)
        if C.shape[1] != self.n_metadata_features_:
            raise ValueError('Metadata feature count differs from training')
        return self.intercept_ + C @ self.metadata_coef_ + self.transform(X) @ self.topic_coef_

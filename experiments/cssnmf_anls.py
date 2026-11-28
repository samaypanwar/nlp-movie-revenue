"""CSSNMF with alternating NNLS and unpenalized regression.

Implements the block updates and scale normalization in Lindstrom et al. (2023),
Algorithms 1--5, https://doi.org/10.3390/a16040187. Batched principal pivoting
solves the NNLS blocks using sufficient statistics. NMF warm initialization is
a deliberate departure from the paper's uniform-random initialization.
"""

import time

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator
from sklearn.decomposition import NMF
from sklearn.utils.validation import check_array, check_is_fitted


def nnls_many(gram, cross, tol=1e-9, max_iter=200, deadline=None):
    """Solve independent NNLS columns, with diagonal preconditioning and KKT audit.

    gram=A.T@A, cross=A.T@B. No document-by-vocabulary dense array is needed.
    The principal-pivot loop uses a single-index fallback to avoid cycling.
    """
    scale = np.sqrt(np.maximum(np.diag(gram), 1e-30))
    g = gram / scale[:, None] / scale[None, :]
    b = np.asarray(cross, dtype=float) / scale[:, None]
    magnitude = np.maximum(np.max(abs(b), axis=0), 1e-12)
    threshold = tol * magnitude
    passive = b > threshold
    x = np.zeros_like(b)
    best = np.full(b.shape[1], gram.shape[0] + 1)
    patience = np.full(b.shape[1], 3)
    active = np.ones(b.shape[1], dtype=bool)
    factorizations = {}
    bit_weights = 1 << np.arange(gram.shape[0], dtype=np.int64)
    for iteration in range(max_iter):
        if deadline is not None and time.monotonic() > deadline:
            raise RuntimeError('Training fit exceeded its time limit')
        indices = np.flatnonzero(active)
        codes = bit_weights @ passive[:, indices]
        order = np.argsort(codes, kind='stable')
        boundaries = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1, len(order)]
        for begin, end in zip(boundaries[:-1], boundaries[1:]):
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError('Training fit exceeded its time limit')
            columns = indices[order[begin:end]]
            pattern = passive[:, columns[0]]
            rows = np.flatnonzero(pattern)
            x[:, columns] = 0
            if len(rows):
                rhs = b[np.ix_(rows, columns)]
                key = int(codes[order[begin]])
                if key not in factorizations:
                    matrix = g[np.ix_(rows, rows)]
                    try:
                        factorizations[key] = ('cholesky', cho_factor(matrix, lower=True, check_finite=False))
                    except np.linalg.LinAlgError:
                        factorizations[key] = ('pinverse', np.linalg.pinv(matrix, rcond=1e-13))
                method, factor = factorizations[key]
                solution = cho_solve(factor, rhs, check_finite=False) if method == 'cholesky' else factor @ rhs
                x[np.ix_(rows, columns)] = solution
        dual = g @ x - b
        violations = ((x < -threshold) & passive) | ((dual < -threshold) & ~passive)
        counts = violations.sum(axis=0)
        active = counts > 0
        if not active.any():
            break
        improved = active & (counts < best)
        best[improved] = counts[improved]
        patience[improved] = 3
        stalled = active & ~improved
        patience[stalled] -= 1
        swap_all = active & (patience >= 0)
        passive[:, swap_all] ^= violations[:, swap_all]
        for column in np.flatnonzero(active & (patience < 0)):
            row = np.flatnonzero(violations[:, column])[-1]
            passive[row, column] = ~passive[row, column]
    x = np.maximum(x, 0)
    gradient = g @ x - b
    projected = np.where(x > threshold, gradient, np.minimum(gradient, 0))
    kkt = float(np.max(np.max(abs(projected), axis=0) / magnitude))
    if not np.isfinite(kkt) or kkt > max(1e-7, 100 * tol):
        raise RuntimeError(f'NNLS block failed KKT audit: {kkt:g}')
    return x / scale[:, None], dict(kkt=kkt, iterations=iteration + 1)


class ANLSCSSNMF(BaseEstimator):
    def __init__(self, n_components=5, supervision_weight=1., random_state=42,
                 max_iter=1500, tol=1e-6, nnls_tol=1e-9, min_iter=10, max_seconds=90):
        self.n_components = n_components
        self.supervision_weight = supervision_weight
        self.random_state = random_state
        self.max_iter = max_iter
        self.tol = tol
        self.nnls_tol = nnls_tol
        self.min_iter = min_iter
        self.max_seconds = max_seconds

    @staticmethod
    def regress(w, y):
        mean = w.mean(axis=0)
        scale = np.maximum(w.std(axis=0), 1e-12)
        beta = np.linalg.lstsq((w - mean) / scale, y - y.mean(), rcond=1e-12)[0] / scale
        return float(y.mean() - mean @ beta), beta

    @staticmethod
    def normalize(w, h, theta):
        scale = h.sum(axis=1)
        if np.any(scale <= 1e-20):
            raise RuntimeError('Degenerate empty topic')
        return w * scale, h / scale[:, None], theta / scale

    def fit(self, X, y):
        deadline = time.monotonic() + self.max_seconds if self.max_seconds else None
        X = sparse.csr_matrix(check_array(X, accept_sparse='csr', ensure_non_negative=True, dtype=float))
        y = np.asarray(y, dtype=float)
        if y.shape != (X.shape[0],) or not np.isfinite(y).all():
            raise ValueError('One finite target per film required')
        if self.supervision_weight < 0:
            raise ValueError('Nonnegative lambda required')
        initializer = NMF(n_components=self.n_components, init='nndsvdar', random_state=self.random_state,
                          max_iter=1000, tol=1e-5)
        w = initializer.fit_transform(X)
        h = initializer.components_.copy()
        intercept, theta = self.regress(w, y)
        w, h, theta = self.normalize(w, h, theta)
        squared = float(X.multiply(X).sum())
        lam = self.supervision_weight
        self.initializer_iterations_ = initializer.n_iter_

        def loss(w, h, intercept, theta):
            reconstruction = squared - 2 * np.sum(w * (X @ h.T)) + np.sum((w.T @ w) * (h @ h.T))
            residual = y - intercept - w @ theta
            return float((reconstruction + lam * (residual @ residual)) / len(y))
        current = loss(w, h, intercept, theta)
        self.objective_history_ = [current]
        self.block_diagnostics_ = []
        self.converged_ = False
        consecutive = 0
        for iteration in range(self.max_iter):
            gram = h @ h.T + lam * np.outer(theta, theta)
            cross = np.asarray(X @ h.T) + lam * (y - intercept)[:, None] * theta
            wt, wd = nnls_many(gram, cross.T, tol=self.nnls_tol, deadline=deadline)
            new_w = wt.T
            new_h, hd = nnls_many(new_w.T @ new_w, np.asarray(X.T @ new_w).T, tol=self.nnls_tol, deadline=deadline)
            new_intercept, new_theta = self.regress(new_w, y)
            new_w, new_h, new_theta = self.normalize(new_w, new_h, new_theta)
            value = loss(new_w, new_h, new_intercept, new_theta)
            if value > current + 1e-8 * max(1, abs(current)):
                raise RuntimeError(f'ANLS objective increased {current:g} -> {value:g}')
            relative = (current - value) / max(abs(current), 1e-12)
            self.block_diagnostics_.append(dict(w_kkt=wd['kkt'], h_kkt=hd['kkt'], relative_improvement=relative))
            w, h, intercept, theta = new_w, new_h, new_intercept, new_theta
            self.objective_history_.append(value)
            current = value
            consecutive = consecutive + 1 if abs(relative) <= self.tol else 0
            if iteration + 1 >= self.min_iter and consecutive >= 3:
                self.converged_ = True
                break
        self.n_iter_ = iteration + 1
        self.components_ = h
        self.training_weights_ = w
        self.intercept_ = intercept
        self.topic_coef_ = theta
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, 'components_')
        X = sparse.csr_matrix(check_array(X, accept_sparse='csr', ensure_non_negative=True, dtype=float))
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Vocabulary mismatch')
        weights, diagnostic = nnls_many(self.components_ @ self.components_.T, np.asarray(X @ self.components_.T).T, tol=self.nnls_tol)
        self.inference_kkt_ = diagnostic['kkt']
        return weights.T

    def predict(self, X):
        return self.intercept_ + self.transform(X) @ self.topic_coef_

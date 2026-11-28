"""Ridge selection on independently fitted chronological validation folds.

Every RidgeFold must contain features fitted on its training rows only. In
particular, vocabulary, topic models, pooling, imputation and scaling must not
be fitted before splitting. Selection minimizes pooled validation-film MAE.
"""

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge


@dataclass
class RidgeFold:
    train_metadata: Any
    validation_metadata: Any
    train_target: Any
    validation_target: Any
    train_plot: Any = None
    validation_plot: Any = None
    name: str = ''


@dataclass
class RidgeCandidate:
    alpha: float
    plot_weight: float
    mean_mae: float
    fold_mae: list[float]
    n_validation: list[int]


@dataclass
class RidgeSearchResult:
    alpha: float
    plot_weight: float
    mean_mae: float
    candidates: list[RidgeCandidate]


def _design(metadata, plot=None, plot_weight=1.0):
    metadata = sparse.csr_matrix(metadata, dtype=float)
    if plot is None:
        return metadata
    plot = sparse.csr_matrix(plot, dtype=float)
    if metadata.shape[0] != plot.shape[0]:
        raise ValueError('Metadata and plot features must have the same rows')
    return sparse.hstack([metadata, plot * plot_weight], format='csr')


@dataclass
class FittedRidge:
    model: Ridge
    plot_weight: float
    has_plot: bool

    def predict(self, metadata, plot=None):
        if (plot is not None) != self.has_plot:
            raise ValueError('Prediction plot presence must match training')
        return self.model.predict(_design(metadata, plot, self.plot_weight))


def fit_ridge(metadata, target, *, alpha, plot=None, plot_weight=1.0):
    """Fit one selected configuration; all preprocessing belongs to the caller."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be positive and finite')
    if not np.isfinite(plot_weight) or plot_weight <= 0:
        raise ValueError('plot_weight must be positive and finite')
    target = np.asarray(target, dtype=float).reshape(-1)
    design = _design(metadata, plot, plot_weight)
    if design.shape[0] != len(target) or not len(target):
        raise ValueError('Training features and target must have matching nonempty rows')
    if not np.isfinite(target).all():
        raise ValueError('Targets must be finite')
    model = Ridge(alpha=float(alpha), solver='lsqr', tol=1e-6)
    model.fit(design, target)
    return FittedRidge(model, float(plot_weight), plot is not None)


def search_ridge(
    folds: Iterable[RidgeFold], *,
    alphas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    plot_weights=(1.0,),
):
    """Tune alpha and optional text-block strength using earlier-year folds.

    Text weight changes its relative ridge penalty, while alpha changes overall
    regularization. Controls-only models search alpha once per value. Exact ties
    retain the first configuration in the supplied grid.
    """
    folds = list(folds)
    alphas = tuple(alphas)
    plot_weights = tuple(plot_weights)
    if not folds or not alphas or not plot_weights:
        raise ValueError('Provide at least one fold, alpha, and plot weight')
    has_plot = folds[0].train_plot is not None
    for fold in folds:
        if (fold.train_plot is not None) != has_plot or (fold.validation_plot is not None) != has_plot:
            raise ValueError('All train/validation folds must agree on plot presence')
        n = len(fold.validation_target)
        if n == 0 or fold.validation_metadata.shape[0] != n:
            raise ValueError('Validation features and target must have matching nonempty rows')
        if not np.isfinite(np.asarray(fold.validation_target, dtype=float)).all():
            raise ValueError('Validation targets must be finite')
    candidates = []
    for alpha in alphas:
        for weight in (plot_weights if has_plot else (1.0,)):
            fold_mae, counts = [], []
            for fold in folds:
                fitted = fit_ridge(fold.train_metadata, fold.train_target,
                                   alpha=alpha, plot=fold.train_plot, plot_weight=weight)
                prediction = fitted.predict(fold.validation_metadata, fold.validation_plot)
                target = np.asarray(fold.validation_target, dtype=float).reshape(-1)
                fold_mae.append(float(np.mean(np.abs(target - prediction))))
                counts.append(len(target))
            candidates.append(RidgeCandidate(float(alpha), float(weight),
                              float(np.average(fold_mae, weights=counts)), fold_mae, counts))
    best = min(candidates, key=lambda candidate: candidate.mean_mae)
    return RidgeSearchResult(best.alpha, best.plot_weight, best.mean_mae, candidates)

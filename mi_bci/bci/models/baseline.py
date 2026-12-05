"""Reference models used for harness tests and sanity baselines (orchestrator-owned)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import register


class Flatten(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.reshape(len(X), -1)


class LogVar(BaseEstimator, TransformerMixin):
    """log-variance per channel (stateless)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log(np.var(X, axis=2) + 1e-12)


@register("dummy_prior")
def dummy_prior():
    return make_pipeline(Flatten(), DummyClassifier(strategy="prior"))


@register("logvar_slda")
def logvar_slda():
    """Log-variance of each (already band-passed) channel + shrinkage LDA."""
    return make_pipeline(LogVar(), StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))

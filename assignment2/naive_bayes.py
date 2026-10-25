"""Bernoulli naive Bayes, implemented with NumPy only.

Input contract: raw MNIST intensities in [0, 255], shape (n, 784).
Both black and white pixels contribute to the likelihood.
"""
import numpy as np


def _images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784)")
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError("X must contain finite numeric pixels")
    if np.any(X < 0) or np.any(X > 255):
        raise ValueError("Expected raw pixel intensities in [0, 255]")
    return X


class NaiveBayesClassifier:
    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)
        self.pixel_threshold = 128

    def fit(self, X, y):
        X = _images(X)
        y = np.asarray(y)
        if y.shape != (len(X),) or not len(y):
            raise ValueError("y must contain one label per image; training must be nonempty")
        if not np.isin(y, np.arange(10)).all():
            raise ValueError("Labels must be integers from 0 to 9")
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.class_count_ = np.bincount(y, minlength=10)
        self.class_log_prior_ = np.log((self.class_count_ + self.alpha) /
                                       (len(y) + 10 * self.alpha))
        self.pixel_threshold_ = float(self.pixel_threshold)
        if not np.isfinite(self.pixel_threshold_) or not 0 <= self.pixel_threshold_ <= 254:
            raise ValueError("pixel_threshold must be in [0, 254]")
        binary = X > self.pixel_threshold_
        counts = np.array([binary[y == c].sum(axis=0) for c in self.classes_])
        p = (counts + self.alpha) / (self.class_count_[:, None] + 2 * self.alpha)
        self.feature_log_prob_ = np.log(p)
        self.feature_log_neg_prob_ = np.log1p(-p)
        self._weights = self.feature_log_prob_ - self.feature_log_neg_prob_
        self._bias = self.class_log_prior_ + self.feature_log_neg_prob_.sum(axis=1)
        return self

    def _log_joint(self, X):
        if not hasattr(self, "_weights"):
            raise RuntimeError("Call fit before prediction")
        X = _images(X)
        result = np.empty((len(X), 10), dtype=np.float64)
        for start in range(0, len(X), 2048):
            block = (X[start:start + 2048] > self.pixel_threshold_).astype(np.float64)
            result[start:start + 2048] = block @ self._weights.T + self._bias
        return result

    def predict(self, X):
        return self._log_joint(X).argmax(axis=1)

    def predict_proba(self, X):
        scores = self._log_joint(X)
        scores -= scores.max(axis=1, keepdims=True)
        p = np.exp(scores)
        return p / p.sum(axis=1, keepdims=True)

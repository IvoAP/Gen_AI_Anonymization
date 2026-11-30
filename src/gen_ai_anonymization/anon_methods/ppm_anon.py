import numpy as np
import scipy.linalg as la


class PPMAnonymizer:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.matrix_: np.ndarray | None = None

    def fit(self, features: np.ndarray) -> "PPMAnonymizer":
        if features.ndim != 2 or len(features) < 2 or features.shape[1] < 2:
            raise ValueError("PPM requires at least two records and two features.")
        data = np.asarray(features, dtype=np.float64)
        if not np.isfinite(data).all():
            raise ValueError("PPM requires finite features.")
        mean = data.mean(axis=0)
        covariance = np.cov(data, rowvar=False)
        eigenvalues, eigenvectors = la.eigh(covariance)
        eigenvectors = eigenvectors[:, np.argsort(eigenvalues)[::-1]]
        shuffled = eigenvectors.T.copy()
        rng = np.random.default_rng(self.seed)
        for row in shuffled:
            rng.shuffle(row)
        self.mean_ = mean
        self.matrix_ = eigenvectors @ shuffled
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.matrix_ is None:
            raise ValueError("Fit PPM before transforming features.")
        if features.ndim != 2 or features.shape[1] != len(self.mean_):
            raise ValueError("Features must match the columns used to fit PPM.")
        if not np.isfinite(features).all():
            raise ValueError("PPM requires finite features.")
        return ((features - self.mean_) @ self.matrix_ + self.mean_).astype(np.float32)

    def fit_transform(self, features: np.ndarray) -> np.ndarray:
        return self.fit(features).transform(features)

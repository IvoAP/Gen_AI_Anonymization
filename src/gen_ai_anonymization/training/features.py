import numpy as np


def encode_public_features(features: np.ndarray) -> np.ndarray:
    """Apply a fixed, row-wise transform without learning dataset statistics."""
    if features.ndim != 2:
        raise ValueError("Features must be a two-dimensional array.")
    np.nan_to_num(features, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)
    np.clip(features, -1e6, 1e6, out=features)
    for column in range(features.shape[1]):
        values = features[:, column]
        np.divide(values, 1.0 + np.abs(values), out=values)
    return features

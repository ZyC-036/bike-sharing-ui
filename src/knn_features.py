
import numpy as np


def knn_cyclical_encoding(X, period):
    X = np.asarray(X, dtype=float)

    return np.column_stack([
        np.sin(2 * np.pi * X / period),
        np.cos(2 * np.pi * X / period)
    ])


def knn_replace_zero_humidity(X):
    X = np.asarray(X, dtype=float).copy()
    X[X == 0] = np.nan
    return X

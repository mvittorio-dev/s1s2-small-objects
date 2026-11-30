"""Optical small-object detection: Reed–Xiaoli (RX) anomaly detector.

RX scores each pixel by its Mahalanobis distance from the background spectrum.
For sub-pixel to few-pixel objects at 10 m (boats, vehicles, rooftop solar,
oil-pad equipment) it is a strong, training-free baseline. A *local* variant uses
a sliding background window, which handles heterogeneous scenes better.
"""
import numpy as np
from scipy import ndimage


def rx_detector(img, mask=None, local_window=None):
    """img: (bands, rows, cols). Returns RX score (rows, cols) ~ chi2(bands) under background."""
    X = np.asarray(img, float)
    b, r, c = X.shape
    if local_window is None:
        P = X.reshape(b, -1).T
        use = P if mask is None else P[~np.asarray(mask, bool).ravel()]
        mu = np.median(use, 0)
        S = np.cov((use - mu).T) + 1e-9 * np.eye(b)
        D = P - mu
        return np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D).reshape(r, c)
    # local RX: per-pixel background mean, global covariance (fast approximation)
    mu = np.stack([ndimage.uniform_filter(X[i], local_window) for i in range(b)])
    D = (X - mu).reshape(b, -1).T
    S = np.cov(D.T) + 1e-9 * np.eye(b)
    return np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D).reshape(r, c)

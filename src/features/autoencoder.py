"""
Denoising Autoencoder for non-linear dimensionality reduction of FRED-MD.

An autoencoder learns a compressed latent representation of the 127
FRED-MD variables through a bottleneck layer.  Adding Gaussian noise to
the *input* (denoising objective) encourages the network to learn robust
features that generalize better than a plain autoencoder.

This module is intentionally framework-agnostic: the ``Autoencoder``
class wraps PyTorch but exposes a scikit-learn-style ``fit`` /
``transform`` interface so it can slot into the same pipeline as the PCA
variants.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Autoencoder:
    """Denoising Autoencoder for FRED-MD dimensionality reduction.

    Parameters
    ----------
    latent_dim:
        Size of the bottleneck / latent representation.
    hidden_dims:
        List of hidden layer widths for the encoder (mirrored in the
        decoder).
    noise_std:
        Standard deviation of the Gaussian noise added to inputs during
        training (denoising objective).  Set to ``0`` for a plain
        autoencoder.
    epochs:
        Number of training epochs.
    batch_size:
        Mini-batch size.
    lr:
        Adam learning rate.
    random_state:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        latent_dim: int = 20,
        hidden_dims: list[int] | None = None,
        noise_std: float = 0.1,
        epochs: int = 100,
        batch_size: int = 64,
        lr: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims or [128, 64]
        self.noise_std = noise_std
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

    def fit(self, X: pd.DataFrame | np.ndarray) -> "Autoencoder":
        """Train the autoencoder on ``X``.

        Parameters
        ----------
        X:
            Feature matrix (T × p).

        Returns
        -------
        self
        """
        raise NotImplementedError

    def transform(
        self,
        X: pd.DataFrame | np.ndarray,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        """Encode ``X`` to the latent representation.

        Parameters
        ----------
        X:
            Feature matrix (T × p) with the same columns as training data.
        index:
            Optional DatetimeIndex to attach to the output DataFrame.

        Returns
        -------
        pd.DataFrame
            Latent codes (T × latent_dim).
        """
        raise NotImplementedError

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        """Convenience method combining :meth:`fit` and :meth:`transform`."""
        raise NotImplementedError

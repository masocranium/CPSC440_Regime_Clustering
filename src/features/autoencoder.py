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

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False


class _EncoderDecoder(nn.Module if TORCH_AVAILABLE else object):
    """Internal PyTorch encoder-decoder network."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int],
    ) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for Autoencoder. Install it with: pip install torch")
        super().__init__()

        # Build encoder
        enc_layers: list[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            enc_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        enc_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Build decoder (mirror)
        dec_layers: list[nn.Module] = []
        in_dim = latent_dim
        for h in reversed(hidden_dims):
            dec_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        dec_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x)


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
        self._model: _EncoderDecoder | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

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
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required. Install it with: pip install torch")

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        self._mean = X_arr.mean(axis=0)
        self._std = X_arr.std(axis=0) + 1e-8
        X_scaled = (X_arr - self._mean) / self._std

        input_dim = X_scaled.shape[1]
        self._model = _EncoderDecoder(input_dim, self.latent_dim, self.hidden_dims)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        dataset = TensorDataset(torch.from_numpy(X_scaled))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model.train()
        for _ in range(self.epochs):
            for (batch,) in loader:
                noisy = batch + self.noise_std * torch.randn_like(batch)
                optimizer.zero_grad()
                recon = self._model(noisy)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()

        self._model.eval()
        return self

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
        if self._model is None:
            raise RuntimeError("Autoencoder has not been fitted. Call fit() first.")
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required. Install it with: pip install torch")

        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = (X_arr - self._mean) / self._std

        with torch.no_grad():
            latent = self._model.encode(torch.from_numpy(X_scaled)).numpy()

        columns = [f"AE{i + 1}" for i in range(latent.shape[1])]
        if index is None and isinstance(X, pd.DataFrame):
            index = X.index
        return pd.DataFrame(latent, index=index, columns=columns)

    def fit_transform(
        self,
        X: pd.DataFrame | np.ndarray,
        index: pd.Index | None = None,
    ) -> pd.DataFrame:
        """Convenience method combining :meth:`fit` and :meth:`transform`."""
        return self.fit(X).transform(X, index=index)

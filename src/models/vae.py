"""Shared standard-Gaussian-prior VAE embedder.

Used by the VAE+GMM and VAE+HMM stacks. Unlike `mixture_vae.MixtureVAE` (which
uses a learned mixture-of-Gaussians prior / VaDE), this module fits a plain
diagonal-Gaussian prior VAE and hands off the posterior mean μ(x) to a
downstream GMM or HMM clustering stage.

This deliberately isolates the "nonlinear manifold" step from the "cluster
density/sequence" step, providing a cleaner ablation point against MixtureVAE
(which fuses them) and AE+{GMM,HMM} (no variational regularization).
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class StandardVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=10, hidden_dims=(128, 64)):
        super().__init__()
        self.latent_dim = latent_dim

        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev = h
        self.encoder = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev, latent_dim)
        self.fc_logvar = nn.Linear(prev, latent_dim)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z


def _kl_standard_normal(mu, logvar):
    """KL(q(z|x) || N(0, I)), summed over dims and averaged over batch."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()


def train_vae(X, latent_dim=10, hidden_dims=(128, 64),
              n_epochs=200, lr=1e-3, batch_size=64, weight_decay=0.0,
              beta_max=1.0, beta_warmup_epochs=50,
              temporal_lambda=0.0, grad_clip_norm=5.0, random_state=42):
    """Fit a standard-Gaussian-prior VAE and return (model, Z_df, history).

    Z_df uses posterior means μ(x) — stable and deterministic at inference, so
    downstream GMM/HMM fits don't see sampling noise.
    """
    if random_state is not None:
        torch.manual_seed(int(random_state))
        np.random.seed(int(random_state))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_tensor = torch.FloatTensor(np.ascontiguousarray(X.values)).to(device)

    model = StandardVAE(X.shape[1], latent_dim=latent_dim,
                        hidden_dims=tuple(hidden_dims)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    dataset = TensorDataset(X_tensor, torch.arange(len(X_tensor)).to(device))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {'total': [], 'recon': [], 'kl': [], 'temporal': []}
    model.train()
    for epoch in range(n_epochs):
        # β-annealing: warm up KL weight from 0 to beta_max over beta_warmup_epochs.
        beta = min(beta_max, beta_max * epoch / max(beta_warmup_epochs, 1))
        epoch_total = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_temp = 0.0

        for batch_x, batch_idx in loader:
            x_recon, mu, logvar, z = model(batch_x)
            recon = F.mse_loss(x_recon, batch_x, reduction='sum') / batch_x.shape[0]
            kl = _kl_standard_normal(mu, logvar)
            loss = recon + beta * kl

            if temporal_lambda > 0:
                sorted_idx = torch.sort(batch_idx)[1]
                z_sorted = z[sorted_idx]
                if len(z_sorted) > 1:
                    temp = temporal_lambda * (z_sorted[1:] - z_sorted[:-1]).pow(2).sum() / len(z_sorted)
                    loss = loss + temp
                    epoch_temp += float(temp.item())

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            epoch_total += float(loss.item())
            epoch_recon += float(recon.item())
            epoch_kl += float(kl.item())

        n_batches = max(len(loader), 1)
        history['total'].append(epoch_total / n_batches)
        history['recon'].append(epoch_recon / n_batches)
        history['kl'].append(epoch_kl / n_batches)
        history['temporal'].append(epoch_temp / n_batches)

    # Posterior means for downstream clustering (deterministic, noise-free).
    model.eval()
    with torch.no_grad():
        mu_all, _ = model.encode(X_tensor)
        z_np = mu_all.cpu().numpy()

    Z_df = pd.DataFrame(z_np, index=X.index,
                        columns=[f'z_{i}' for i in range(latent_dim)])
    return model, Z_df, history

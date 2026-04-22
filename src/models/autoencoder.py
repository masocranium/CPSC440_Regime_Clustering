"""Shared deterministic autoencoder embedder.

Used by the AE+GMM and AE+HMM stacks. Trains a plain MLP autoencoder
(encoder → latent → decoder) on MSE reconstruction loss with an optional
temporal smoothness penalty. Returns the latent embedding as a DataFrame
so downstream clustering can be swapped (GMM, HMM, K-Means) without touching
the feature-learning step.

Deliberately mirrors the structure of `mixture_vae.MixtureVAE` to keep the
deep-stack ablation honest: the only differences vs. VAE+{GMM,HMM} are
(a) no reparameterization / KL, (b) no learned mixture prior.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=10, hidden_dims=(128, 64)):
        super().__init__()
        self.latent_dim = latent_dim

        enc_layers = []
        prev = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev = h
        enc_layers.append(nn.Linear(prev, latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        prev = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev = h
        dec_layers.append(nn.Linear(prev, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


def train_autoencoder(X, latent_dim=10, hidden_dims=(128, 64),
                      n_epochs=200, lr=1e-3, batch_size=64, weight_decay=0.0,
                      temporal_lambda=0.0, grad_clip_norm=5.0, random_state=42):
    """Fit the AE and return (model, Z_df, history).

    `temporal_lambda > 0` adds λ · ||z_t - z_{t-1}||² / T inside each mini-batch
    (sorted by original index), matching the smoothness term in MixtureVAE.
    """
    if random_state is not None:
        torch.manual_seed(int(random_state))
        np.random.seed(int(random_state))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_tensor = torch.FloatTensor(np.ascontiguousarray(X.values)).to(device)

    model = Autoencoder(X.shape[1], latent_dim=latent_dim,
                        hidden_dims=tuple(hidden_dims)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    dataset = TensorDataset(X_tensor, torch.arange(len(X_tensor)).to(device))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {'recon': [], 'temporal': []}
    model.train()
    for _epoch in range(n_epochs):
        epoch_recon = 0.0
        epoch_temp = 0.0
        for batch_x, batch_idx in loader:
            x_recon, z = model(batch_x)
            recon = nn.functional.mse_loss(x_recon, batch_x, reduction='sum') / batch_x.shape[0]
            loss = recon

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

            epoch_recon += float(recon.item())

        n_batches = max(len(loader), 1)
        history['recon'].append(epoch_recon / n_batches)
        history['temporal'].append(epoch_temp / n_batches)

    # Final latent embedding (eval mode so BatchNorm uses running stats).
    model.eval()
    with torch.no_grad():
        z_all = model.encode(X_tensor).cpu().numpy()

    Z_df = pd.DataFrame(z_all, index=X.index,
                        columns=[f'z_{i}' for i in range(latent_dim)])
    return model, Z_df, history

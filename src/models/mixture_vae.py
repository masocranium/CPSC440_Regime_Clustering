"""Model 7: Mixture VAE (VaDE-style Variational Deep Embedding)"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.mixture import GaussianMixture


class MixtureVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=5, n_clusters=3, hidden_dims=[128, 64]):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_clusters = n_clusters

        # Encoder
        enc_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            enc_layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim) 

        # Decoder
        dec_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.BatchNorm1d(h)])
            prev_dim = h
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

        # Mixture prior parameters (learnable)
        self.pi_logits = nn.Parameter(torch.zeros(n_clusters))
        self.mu_c = nn.Parameter(torch.randn(n_clusters, latent_dim) * 0.1) # init as tiny values near 0 
        self.logvar_c = nn.Parameter(torch.zeros(n_clusters, latent_dim))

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
        x_recon = self.decode(z)
        return x_recon, mu, logvar, z

    def get_cluster_probs(self, z):
        """Compute P(c|z) for each cluster."""
        pi = F.softmax(self.pi_logits, dim=0)
        log_probs = []
        for c in range(self.n_clusters):
            mu_c = self.mu_c[c]
            logvar_c = self.logvar_c[c]
            log_p = -0.5 * (logvar_c + (z - mu_c)**2 / torch.exp(logvar_c)).sum(dim=1)
            log_probs.append(log_p + torch.log(pi[c] + 1e-10))
        log_probs = torch.stack(log_probs, dim=1)
        return F.softmax(log_probs, dim=1)


def vade_loss(x, x_recon, mu, logvar, z, model, beta=1.0):
    """VaDE ELBO loss."""
    # Reconstruction
    recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.shape[0]

    # KL divergence with mixture prior
    pi = F.softmax(model.pi_logits, dim=0)
    kl = 0
    gamma = model.get_cluster_probs(z)  # (B, K)

    for c in range(model.n_clusters):
        mu_c = model.mu_c[c]
        logvar_c = model.logvar_c[c]
        # KL(q(z|x) || p(z|c))
        kl_c = 0.5 * (logvar_c - logvar + (torch.exp(logvar) + (mu - mu_c)**2) / torch.exp(logvar_c) - 1).sum(dim=1)
        # Weighted by gamma
        kl += (gamma[:, c] * (kl_c - torch.log(pi[c] + 1e-10) + torch.log(gamma[:, c] + 1e-10))).mean()

    return recon_loss + beta * kl, recon_loss, kl


def fit_mixture_vae(X, latent_dim=5, n_clusters=3, hidden_dims=[128, 64],
                    n_epochs=200, lr=1e-3, beta_max=1.0, beta_warmup=50,
                    temporal_lambda=0.1, batch_size=64, random_state=42):
    """
    Train Mixture VAE with beta-annealing and temporal regularization.
    """
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_tensor = torch.FloatTensor(np.ascontiguousarray(X.values)).to(device)

    model = MixtureVAE(X.shape[1], latent_dim, n_clusters, hidden_dims).to(device)

    # Pre-train: initialize cluster params with GMM on encoder output
    model.eval()
    with torch.no_grad():
        mu_init, _ = model.encode(X_tensor)
        mu_np = mu_init.cpu().numpy()
    gmm_init = GaussianMixture(n_components=n_clusters, covariance_type='diag',
                               random_state=random_state)
    gmm_init.fit(mu_np)
    model.mu_c.data = torch.FloatTensor(gmm_init.means_).to(device)
    model.logvar_c.data = torch.log(torch.FloatTensor(gmm_init.covariances_).to(device) + 1e-10)
    model.pi_logits.data = torch.log(torch.FloatTensor(gmm_init.weights_).to(device) + 1e-10)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = TensorDataset(X_tensor, torch.arange(len(X_tensor)).to(device))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    history = {'total': [], 'recon': [], 'kl': [], 'temporal': []}

    model.train()
    for epoch in range(n_epochs):
        beta = min(beta_max, beta_max * epoch / max(beta_warmup, 1))
        epoch_loss = 0
        epoch_recon = 0
        epoch_kl = 0
        epoch_temp = 0

        for batch_x, batch_idx in loader:
            x_recon, mu, logvar, z = model(batch_x)
            loss, recon, kl = vade_loss(batch_x, x_recon, mu, logvar, z, model, beta)

            # Temporal regularization
            temp_loss = torch.tensor(0.0, device=device)
            if temporal_lambda > 0:
                sorted_idx = torch.sort(batch_idx)[1]
                z_sorted = z[sorted_idx]
                if len(z_sorted) > 1:
                    temp_loss = temporal_lambda * (z_sorted[1:] - z_sorted[:-1]).pow(2).sum() / len(z_sorted)
                    loss = loss + temp_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_recon += recon.item()
            epoch_kl += kl.item()
            epoch_temp += temp_loss.item()

        n_batches = len(loader)
        history['total'].append(epoch_loss / n_batches)
        history['recon'].append(epoch_recon / n_batches)
        history['kl'].append(epoch_kl / n_batches)
        history['temporal'].append(epoch_temp / n_batches)

    # Extract results
    model.eval()
    with torch.no_grad():
        mu_all, _ = model.encode(X_tensor)
        z_all = mu_all  # Use mean for regime assignment
        probs = model.get_cluster_probs(z_all).cpu().numpy()
        labels = probs.argmax(axis=1)
        z_np = z_all.cpu().numpy()

    Z_df = pd.DataFrame(z_np, index=X.index,
                        columns=[f'z_{i}' for i in range(latent_dim)])

    result = {
        'model': model,
        'labels': labels,
        'probabilities': probs,
        'Z': Z_df,
        'history': history,
        'final_elbo': history['total'][-1],
        'final_recon': history['recon'][-1],
        'final_kl': history['kl'][-1],
        'latent_dim': latent_dim,
        'n_clusters': n_clusters,
    }
    return result



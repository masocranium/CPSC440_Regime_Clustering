# Examples

End-to-end pipeline walkthroughs for each regime-clustering model. Every
subdirectory is runnable two ways:

- `run.sh` — bash pipeline using the CLI entry points.
- `<model>_example.py` — the same pipeline wired through the Python package.

Both paths perform: **Phase 1+2** (train + persist) → **Phase 3** (evaluate) →
**exemplar selection** → **visualization**.

| Folder | Model name | Config | Primary results table |
| --- | --- | --- | --- |
| [baseline/](baseline/) | `PCA+KMeans` | `configs/baseline.yaml` | `results_kmeans` |
| [gmm/](gmm/) | `PCA+GMM` | `configs/gmm.yaml` | `results_gmm` |
| [lda/](lda/) | `LDA+KMeans` | `configs/lda.yaml` | `results_lda` |
| [qda/](qda/) | `QDA+KMeans` | `configs/qda.yaml` | `results_qda` |
| [hmm/](hmm/) | `GaussianHMM` | `configs/hmm.yaml` | `results_gaussian_hmm` |
| [kernel_pca/](kernel_pca/) | `KernelPCA+KMeans` | `configs/kernel_pca.yaml` | `results_kmeans` |
| [spectral_hmm/](spectral_hmm/) | `SC-HMM` | `configs/spectral_hmm.yaml` | `results_spectral_hmm` |
| [mixture_vae/](mixture_vae/) | `MixtureVAE` | `configs/mixture_vae.yaml` | `results_mixture_vae` |
| [diffusion_map/](diffusion_map/) | `DiffusionMap+KMeans` | `configs/diffusion_map.yaml` | `results_kmeans` |
| [ae_gmm/](ae_gmm/) | `AE+GMM` | `configs/ae_gmm.yaml` | `results_gmm` |
| [ae_hmm/](ae_hmm/) | `AE+HMM` | `configs/ae_hmm.yaml` | `results_gaussian_hmm` |
| [vae_gmm/](vae_gmm/) | `VAE+GMM` | `configs/vae_gmm.yaml` | `results_gmm` |
| [vae_hmm/](vae_hmm/) | `VAE+HMM` | `configs/vae_hmm.yaml` | `results_gaussian_hmm` |

See `PIPELINE.md` in the repo root for the full reference.

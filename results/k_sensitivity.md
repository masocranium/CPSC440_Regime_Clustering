### K-sensitivity: Silhouette

| Model            | k=2   | k=3    | k=4   |
|------------------|-------|--------|-------|
| GaussianHMM      | —     | —      | 0.046 |
| KernelPCA+KMeans | 0.249 | —      | —     |
| LDA+KMeans       | 0.736 | —      | —     |
| MixtureVAE       | —     | -0.130 | —     |
| PCA+GMM          | 0.180 | —      | —     |
| PCA+KMeans       | 0.088 | —      | —     |
| QDA+KMeans       | —     | —      | 0.975 |
| SC-HMM           | 0.176 | —      | —     |

### K-sensitivity: ARI vs NBER

| Model            | k=2   | k=3    | k=4   |
|------------------|-------|--------|-------|
| GaussianHMM      | —     | —      | 0.248 |
| KernelPCA+KMeans | 0.331 | —      | —     |
| LDA+KMeans       | 0.864 | —      | —     |
| MixtureVAE       | —     | -0.116 | —     |
| PCA+GMM          | 0.419 | —      | —     |
| PCA+KMeans       | 0.161 | —      | —     |
| QDA+KMeans       | —     | —      | 0.356 |
| SC-HMM           | 0.064 | —      | —     |

### K-sensitivity: TP F1

| Model            | k=2   | k=3   | k=4   |
|------------------|-------|-------|-------|
| GaussianHMM      | —     | —     | 0.632 |
| KernelPCA+KMeans | 0.235 | —     | —     |
| LDA+KMeans       | 0.750 | —     | —     |
| MixtureVAE       | —     | 0.040 | —     |
| PCA+GMM          | 0.234 | —     | —     |
| PCA+KMeans       | 0.185 | —     | —     |
| QDA+KMeans       | —     | —     | 0.857 |
| SC-HMM           | 0.091 | —     | —     |

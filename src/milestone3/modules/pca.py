"""PCA and probabilistic PCA.

Both models have the same three abilities as the other models (fit, embed, decode):

    model = pca.PCA(number_of_components=50)       # or pca.ProbabilisticPCA(...)
    model.fit(adata)                                 # learns from adata.X (log-normalised values)
    latent = model.embed(adata)                      # cells x number_of_components
    expression = model.decode(latent)                # back to log-normalised values per gene

PCA keeps the top directions of variation. Probabilistic PCA (Tipping and Bishop 1999) is the same
model with Gaussian noise added: x = W z + mean + noise, z ~ N(0, I), noise ~ N(0, noise_variance I).
Its maximum-likelihood fit has a closed form from the same eigenvectors, so neither model needs
training loops. Both are computed with PyTorch from the gene-by-gene covariance matrix, so the
data never has to be stored as one dense matrix.
"""
import numpy as np
import torch
from scipy import sparse

NUMBER_OF_COMPONENTS = 50


def gene_mean_and_covariance(adata):
    """Mean of every gene and the gene-by-gene covariance of adata.X."""
    values = sparse.csr_matrix(adata.X, dtype=np.float64)
    number_of_cells = values.shape[0]
    mean = np.asarray(values.mean(axis=0)).ravel()
    second_moment = (values.T @ values).toarray() / number_of_cells
    covariance = second_moment - np.outer(mean, mean)
    return torch.tensor(mean), torch.tensor(covariance)


def to_tensor(adata):
    values = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    return torch.tensor(values, dtype=torch.float64)


class PCA:
    name = "pca"
    can_decode = True

    def __init__(self, number_of_components=NUMBER_OF_COMPONENTS):
        self.number_of_components = number_of_components

    def fit(self, adata, seed=0):
        """seed is not used (the fit has no randomness); it is here so every model is called the same way."""
        self.genes = list(adata.var_names)
        self.mean, covariance = gene_mean_and_covariance(adata)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)        # smallest first
        order = torch.argsort(eigenvalues, descending=True)
        self.all_eigenvalues = eigenvalues[order].clamp_min(0)
        self.components = eigenvectors[:, order[:self.number_of_components]]   # genes x components
        self.explained_variance = self.all_eigenvalues[:self.number_of_components]
        self.explained_variance_ratio = self.explained_variance / self.all_eigenvalues.sum()
        return self

    def embed(self, adata):
        values = to_tensor(adata[:, self.genes])
        return ((values - self.mean) @ self.components).numpy()

    def decode(self, latent):
        return (torch.tensor(latent, dtype=torch.float64) @ self.components.T + self.mean).numpy()


class ProbabilisticPCA(PCA):
    name = "probabilistic_pca"

    def fit(self, adata, seed=0):
        super().fit(adata)
        number_of_genes = len(self.genes)
        # noise variance = average variance of the directions that were left out
        left_out = self.all_eigenvalues[self.number_of_components:]
        self.noise_variance = float(left_out.sum() / max(number_of_genes - self.number_of_components, 1))
        scale = (self.explained_variance - self.noise_variance).clamp_min(0).sqrt()
        self.loadings = self.components * scale                       # W, genes x components
        identity = torch.eye(self.number_of_components, dtype=torch.float64)
        self.posterior_matrix = self.loadings.T @ self.loadings + self.noise_variance * identity   # M
        return self

    def embed(self, adata):
        """Posterior mean of z for each cell: M^-1 W^T (x - mean)."""
        values = to_tensor(adata[:, self.genes])
        return torch.linalg.solve(self.posterior_matrix, (self.loadings.T @ (values - self.mean).T)).T.numpy()

    def decode(self, latent):
        return (torch.tensor(latent, dtype=torch.float64) @ self.loadings.T + self.mean).numpy()

    def log_likelihood(self, adata):
        """Average log-likelihood per cell under the fitted model (higher is better)."""
        values = to_tensor(adata[:, self.genes]) - self.mean
        covariance = self.loadings @ self.loadings.T + self.noise_variance * torch.eye(len(self.genes), dtype=torch.float64)
        distribution = torch.distributions.MultivariateNormal(torch.zeros(len(self.genes), dtype=torch.float64),
                                                              covariance_matrix=covariance)
        return float(distribution.log_prob(values).mean())

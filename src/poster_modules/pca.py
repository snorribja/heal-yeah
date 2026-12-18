import numpy as np
import torch
from scipy import sparse

NUMBER_OF_COMPONENTS = 50


def gene_mean_and_covariance(adata):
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
        self.genes = list(adata.var_names)
        self.mean, covariance = gene_mean_and_covariance(adata)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        order = torch.argsort(eigenvalues, descending=True)
        self.all_eigenvalues = eigenvalues[order].clamp_min(0)
        self.components = eigenvectors[:, order[:self.number_of_components]]
        self.explained_variance = self.all_eigenvalues[:self.number_of_components]
        self.explained_variance_ratio = self.explained_variance / self.all_eigenvalues.sum()
        return self

    def embed(self, adata):
        values = to_tensor(adata[:, self.genes])
        return ((values - self.mean) @ self.components).numpy()

    def decode(self, latent):
        return (torch.tensor(latent, dtype=torch.float64) @ self.components.T + self.mean).numpy()

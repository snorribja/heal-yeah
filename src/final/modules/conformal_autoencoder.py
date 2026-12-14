"""Conformal autoencoder: an autoencoder whose latent coordinates change in mutually orthogonal directions of gene space.

Formulation (Evangelou et al., "On the parameter combinations that matter and on those that do not", 2023;
Nelson et al., "Thinner latent spaces", 2024): the encoder f(x) is "conformal" when the gradients of its latent
coordinates are orthogonal at every cell,

    grad f_i(x) . grad f_j(x) = 0      for every pair of latent coordinates i != j.

So moving a cell along the direction that changes one coordinate leaves the others unchanged (to first order).
We split the latent space into two blocks, like DisCoVR:

    w   species part: a linear classifier on w must predict the species
    z   shared part: its gradients are orthogonal to those of w, so z does not change in the directions of gene space
        that change w (and with it the species guess)

Unlike DisCoVR there is no adversary and no prior: species is kept out of z only by the orthogonality, which is local
(it holds around each cell), so z can still separate species globally. The comparison in latent_comparison.py checks this.

    model = conformal_autoencoder.ConformalAutoencoder()
    model.fit(adata)                   # adata: raw counts in layers["counts"], obs["species"]
    z, w = model.encode_all(adata)     # shared part and species part, cells x LATENT_DIMENSIONS each
    expression = model.decode(z, w)    # log-normalised expression

Loss per minibatch:
    mean squared error of the reconstructed log-normalised expression (mean over genes, so the weights below do not
    depend on the number of genes)
    + SPECIES_WEIGHT * cross-entropy of the species predicted from w
    + CONFORMAL_WEIGHT * mean squared cosine between the gradients of every pair of latent coordinates
The gradient term needs one backward pass per latent coordinate, so it is computed on JACOBIAN_CELLS cells per minibatch.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional
from scipy import sparse

# ---------------- settings ----------------
LATENT_DIMENSIONS = 10          # size of z and of w (the same as DisCoVR)
HIDDEN_UNITS = 256
SPECIES_WEIGHT = 1.0
CONFORMAL_WEIGHT = 1.0
JACOBIAN_CELLS = 64             # cells per minibatch used for the gradient (conformal) term
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 100
PATIENCE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log_normalise(counts):
    totals = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.log1p(counts / totals * 1e4)


def batch_tensor(matrix, rows):
    return torch.tensor(matrix[rows].toarray(), dtype=torch.float32, device=DEVICE)


# ---------------- the network ----------------
class Network(nn.Module):
    """Smooth activations (SiLU) so the gradients of the encoder are well defined everywhere."""

    def __init__(self, number_of_genes, number_of_species):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(number_of_genes, HIDDEN_UNITS), nn.SiLU(),
                                     nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS), nn.SiLU(),
                                     nn.Linear(HIDDEN_UNITS, 2 * LATENT_DIMENSIONS))
        self.decoder = nn.Sequential(nn.Linear(2 * LATENT_DIMENSIONS, HIDDEN_UNITS), nn.SiLU(),
                                     nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS), nn.SiLU(),
                                     nn.Linear(HIDDEN_UNITS, number_of_genes))
        self.species_classifier = nn.Linear(LATENT_DIMENSIONS, number_of_species)

    def encode(self, log_values):
        latent = self.encoder(log_values)
        return latent[:, :LATENT_DIMENSIONS], latent[:, LATENT_DIMENSIONS:]     # z, w

    def decode(self, shared, specific):
        return self.decoder(torch.cat([shared, specific], dim=1))


def conformal_penalty(network, log_values):
    """Mean squared cosine between the gene-space gradients of every pair of latent coordinates (0 = conformal)."""
    log_values = log_values.detach().requires_grad_(True)
    latent = network.encoder(log_values)
    gradients = []
    for coordinate in range(latent.shape[1]):
        gradient = torch.autograd.grad(latent[:, coordinate].sum(), log_values, create_graph=True)[0]
        gradients.append(gradient)
    jacobian = torch.stack(gradients, dim=1)                          # cells x coordinates x genes
    gram = jacobian @ jacobian.transpose(1, 2)                         # cells x coordinates x coordinates
    lengths = torch.sqrt(torch.diagonal(gram, dim1=1, dim2=2).clamp_min(1e-8))
    cosine = gram / (lengths[:, :, None] * lengths[:, None, :])
    off_diagonal = ~torch.eye(latent.shape[1], dtype=torch.bool, device=log_values.device)
    return (cosine[:, off_diagonal] ** 2).mean()


def losses(network, counts, species, with_penalty=True):
    log_values = log_normalise(counts)
    shared, specific = network.encode(log_values)
    reconstruction = functional.mse_loss(network.decode(shared, specific), log_values, reduction="mean")
    logits = network.species_classifier(specific)
    species_loss = functional.cross_entropy(logits, species)
    species_accuracy = (logits.argmax(1) == species).float().mean()
    penalty = conformal_penalty(network, log_values[:JACOBIAN_CELLS]) if with_penalty else torch.zeros((), device=DEVICE)
    loss = reconstruction + SPECIES_WEIGHT * species_loss + CONFORMAL_WEIGHT * penalty
    return dict(loss=loss, reconstruction=reconstruction, species_loss=species_loss, penalty=penalty,
                species_accuracy=species_accuracy)


# ---------------- the model ----------------
class ConformalAutoencoder:
    name = "conformal_autoencoder"

    def __init__(self, species_column="species"):
        self.species_column = species_column

    def fit(self, adata, seed=0):
        torch.manual_seed(seed)
        random = np.random.default_rng(seed)
        self.genes = list(adata.var_names)
        self.species_names = sorted(adata.obs[self.species_column].astype(str).unique())
        species_codes = adata.obs[self.species_column].astype(str).map(
            {name: number for number, name in enumerate(self.species_names)}).to_numpy()
        species_tensor = torch.tensor(species_codes, device=DEVICE)
        matrix = sparse.csr_matrix(adata.layers["counts"], dtype=np.float32)

        order = random.permutation(adata.n_obs)
        number_validation = max(int(0.1 * adata.n_obs), 2)
        validation_rows, training_rows = order[:number_validation], order[number_validation:]
        # species-balanced sampling, as in DisCoVR
        weights = 1.0 / np.bincount(species_codes[training_rows])[species_codes[training_rows]]
        weights = weights / weights.sum()

        self.network = Network(len(self.genes), len(self.species_names)).to(DEVICE)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=LEARNING_RATE)
        best_loss, best_weights, epochs_without_improvement, history = np.inf, None, 0, []
        for epoch in range(MAX_EPOCHS):
            self.network.train()
            epoch_rows = random.choice(training_rows, size=len(training_rows), replace=True, p=weights)
            log = []
            for start in range(0, len(epoch_rows), BATCH_SIZE):
                rows = epoch_rows[start:start + BATCH_SIZE]
                if len(rows) < 8:
                    continue
                result = losses(self.network, batch_tensor(matrix, rows), species_tensor[rows])
                optimizer.zero_grad()
                result["loss"].backward()
                optimizer.step()
                log.append([result[key].item() for key in ["reconstruction", "species_loss", "penalty", "species_accuracy"]])
            validation = self.validation(matrix, species_tensor, validation_rows)
            reconstruction, species_loss, penalty, species_accuracy = np.mean(log, axis=0)
            history.append(dict(epoch=epoch, reconstruction=reconstruction, species_loss=species_loss,
                                conformal_penalty=penalty, species_accuracy_w=species_accuracy, **validation))
            print(f"  epoch {epoch:3d}  validation loss {validation['validation_loss']:8.2f}  "
                  f"reconstruction {reconstruction:8.2f}  conformal penalty {penalty:.4f}  "
                  f"species accuracy from w {species_accuracy:.2f}")
            if validation["validation_loss"] < best_loss - 1e-4:
                best_loss, epochs_without_improvement = validation["validation_loss"], 0
                best_weights = {key: value.detach().clone() for key, value in self.network.state_dict().items()}
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  stopped at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break
        self.network.load_state_dict(best_weights)
        self.network.eval()
        self.history = pd.DataFrame(history)
        return self

    def validation(self, matrix, species_tensor, rows):
        """Validation loss including the conformal term (it needs gradients, so no torch.no_grad here)."""
        self.network.eval()
        totals = dict(validation_loss=0.0, validation_penalty=0.0)
        for start in range(0, len(rows), 1024):
            chunk = rows[start:start + 1024]
            result = losses(self.network, batch_tensor(matrix, chunk), species_tensor[chunk])
            totals["validation_loss"] += result["loss"].item() * len(chunk)
            totals["validation_penalty"] += result["penalty"].item() * len(chunk)
        return {key: value / len(rows) for key, value in totals.items()}

    @torch.no_grad()
    def encode_all(self, adata):
        """Shared part z and species part w of every cell."""
        self.network.eval()
        matrix = sparse.csr_matrix(adata[:, self.genes].layers["counts"], dtype=np.float32)
        shared, specific = [], []
        for start in range(0, matrix.shape[0], 4096):
            rows = np.arange(start, min(start + 4096, matrix.shape[0]))
            z, w = self.network.encode(log_normalise(batch_tensor(matrix, rows)))
            shared.append(z.cpu())
            specific.append(w.cpu())
        return torch.cat(shared).numpy(), torch.cat(specific).numpy()

    def embed(self, adata):
        return self.encode_all(adata)[0]

    def embed_specific(self, adata):
        return self.encode_all(adata)[1]

    @torch.no_grad()
    def decode(self, shared, specific):
        shared = torch.tensor(shared, dtype=torch.float32, device=DEVICE)
        specific = torch.tensor(specific, dtype=torch.float32, device=DEVICE)
        return self.network.decode(shared, specific).cpu().numpy()

    def gradient_cosines(self, adata, number_of_cells=500, seed=0):
        """Mean |cosine| between the gradients of every pair of latent coordinates, on a random set of cells.
        Rows and columns: z1..zK, w1..wK. Near 0 off the diagonal means the encoder is conformal."""
        random = np.random.default_rng(seed)
        rows = np.sort(random.choice(adata.n_obs, size=min(number_of_cells, adata.n_obs), replace=False))
        matrix = sparse.csr_matrix(adata[:, self.genes].layers["counts"], dtype=np.float32)
        log_values = log_normalise(batch_tensor(matrix, rows)).requires_grad_(True)
        latent = self.network.encoder(log_values)
        jacobian = torch.stack([torch.autograd.grad(latent[:, coordinate].sum(), log_values, retain_graph=True)[0]
                                for coordinate in range(latent.shape[1])], dim=1)
        gram = jacobian @ jacobian.transpose(1, 2)
        lengths = torch.sqrt(torch.diagonal(gram, dim1=1, dim2=2).clamp_min(1e-8))
        cosine = (gram / (lengths[:, :, None] * lengths[:, None, :])).abs().mean(0).detach().cpu().numpy()
        names = [f"z{number + 1}" for number in range(LATENT_DIMENSIONS)] + [f"w{number + 1}" for number in range(LATENT_DIMENSIONS)]
        return pd.DataFrame(cosine, index=names, columns=names)

    # ---------------- saving ----------------
    def save(self, path):
        torch.save(dict(genes=self.genes, species_column=self.species_column, species_names=self.species_names,
                        history=self.history, weights=self.network.state_dict()), path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=False, map_location=DEVICE)
        model = cls(saved["species_column"])
        model.genes, model.species_names, model.history = saved["genes"], saved["species_names"], saved["history"]
        model.network = Network(len(model.genes), len(model.species_names)).to(DEVICE)
        model.network.load_state_dict(saved["weights"])
        model.network.eval()
        return model

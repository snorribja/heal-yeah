import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy import sparse

MIN_CELLS = 20
HIDDEN_UNITS = 800
LATENT_DIMENSIONS = 100
DROPOUT = 0.2
KL_WEIGHT = 5e-5
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def layer(inputs, outputs):
    return [nn.Linear(inputs, outputs), nn.BatchNorm1d(outputs), nn.LeakyReLU(), nn.Dropout(DROPOUT)]


class Network(nn.Module):
    def __init__(self, number_of_genes):
        super().__init__()
        self.encoder = nn.Sequential(*layer(number_of_genes, HIDDEN_UNITS), *layer(HIDDEN_UNITS, HIDDEN_UNITS))
        self.mean = nn.Linear(HIDDEN_UNITS, LATENT_DIMENSIONS)
        self.log_variance = nn.Linear(HIDDEN_UNITS, LATENT_DIMENSIONS)
        self.decoder = nn.Sequential(*layer(LATENT_DIMENSIONS, HIDDEN_UNITS), *layer(HIDDEN_UNITS, HIDDEN_UNITS),
                                     nn.Linear(HIDDEN_UNITS, number_of_genes), nn.ReLU())

    def encode(self, values):
        hidden = self.encoder(values)
        return self.mean(hidden), self.log_variance(hidden)

    def loss(self, values):
        mean, log_variance = self.encode(values)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        reconstruction = self.decoder(latent)
        reconstruction_error = 0.5 * ((reconstruction - values) ** 2).sum(dim=1).mean()
        kl_divergence = -0.5 * (1 + log_variance - mean ** 2 - log_variance.exp()).sum(dim=1).mean()
        return reconstruction_error + KL_WEIGHT * kl_divergence


def batch_tensor(matrix, rows):
    values = matrix[rows]
    values = values.toarray() if sparse.issparse(values) else np.asarray(values)
    return torch.tensor(values, dtype=torch.float32, device=DEVICE)


class ScGen:
    name = "scgen"
    can_decode = True

    def fit(self, adata, seed=0):
        torch.manual_seed(seed)
        random = np.random.default_rng(seed)
        self.genes = list(adata.var_names)
        matrix = sparse.csr_matrix(adata.X, dtype=np.float32)

        order = random.permutation(adata.n_obs)
        number_validation = max(int(0.1 * adata.n_obs), 2)
        validation_rows, training_rows = order[:number_validation], order[number_validation:]

        self.network = Network(len(self.genes)).to(DEVICE)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=LEARNING_RATE)
        best_loss, best_weights, epochs_without_improvement = np.inf, None, 0
        self.history = []
        for epoch in range(MAX_EPOCHS):
            self.network.train()
            random.shuffle(training_rows)
            for start in range(0, len(training_rows), BATCH_SIZE):
                rows = training_rows[start:start + BATCH_SIZE]
                if len(rows) < 2:
                    continue
                loss = self.network.loss(batch_tensor(matrix, rows))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            validation_loss = self.average_loss(matrix, validation_rows)
            self.history.append(dict(epoch=epoch, validation_loss=validation_loss))
            if validation_loss < best_loss - 1e-3:
                best_loss, epochs_without_improvement = validation_loss, 0
                best_weights = {key: value.detach().clone() for key, value in self.network.state_dict().items()}
            else:
                epochs_without_improvement += 1
            if epoch % 10 == 0:
                print(f"  epoch {epoch:3d}  validation loss {validation_loss:.2f}")
            if epochs_without_improvement >= PATIENCE:
                print(f"  stopped at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break
        self.network.load_state_dict(best_weights)
        self.network.eval()
        self.history = pd.DataFrame(self.history)
        return self

    @torch.no_grad()
    def average_loss(self, matrix, rows):
        self.network.eval()
        total = 0.0
        for start in range(0, len(rows), 4096):
            chunk = rows[start:start + 4096]
            total += self.network.loss(batch_tensor(matrix, chunk)).item() * len(chunk)
        return total / len(rows)

    @torch.no_grad()
    def embed(self, adata):
        self.network.eval()
        matrix = sparse.csr_matrix(adata[:, self.genes].X, dtype=np.float32)
        latent = [self.network.encode(batch_tensor(matrix, np.arange(start, min(start + 4096, matrix.shape[0]))))[0]
                  for start in range(0, matrix.shape[0], 4096)]
        return torch.cat(latent).cpu().numpy()

    @torch.no_grad()
    def decode(self, latent):
        self.network.eval()
        return self.network.decoder(torch.tensor(latent, dtype=torch.float32, device=DEVICE)).cpu().numpy()


def sample_means(latent, samples):
    return pd.DataFrame(latent).groupby(np.asarray(samples)).mean()


def injury_shift(latent, cell_info):
    injured = cell_info["injured"].astype(bool).to_numpy()
    injured_mean = sample_means(latent[injured], cell_info["sample"][injured]).mean()
    uninjured_mean = sample_means(latent[~injured], cell_info["sample"][~injured]).mean()
    return (injured_mean - uninjured_mean).to_numpy()


def predict_injured(model, uninjured_adata, shift):
    return model.decode(model.embed(uninjured_adata) + shift)


def shift_and_spread(latent, cell_info, injured, uninjured):
    both = injured | uninjured
    shift = injury_shift(latent[both], cell_info[both])
    spread = np.maximum(latent[uninjured].std(axis=0), 1e-3)
    return shift, spread


def activation_size(shift, spread):
    return float(np.sqrt(np.mean((shift / spread) ** 2)))


def activation_table(latent, cell_info):
    injured_all = cell_info["injured"].astype(bool).to_numpy()
    rows = []
    for (study, outcome, phase, cell_type), cells in cell_info[injured_all].groupby(
            ["study", "outcome", "phase", "cell_type"], observed=True):
        if "unassigned" in cell_type or "_only_" in cell_type:
            continue
        injured = cell_info.index.isin(cells.index)
        groups = cells["group"].unique()
        uninjured = ((cell_info["study"] == study) & (cell_info["cell_type"] == cell_type)
                     & cell_info["group"].isin(groups)).to_numpy() & ~injured_all
        if injured.sum() < MIN_CELLS or uninjured.sum() < MIN_CELLS:
            continue
        shift, spread = shift_and_spread(latent, cell_info, injured, uninjured)
        rows.append(dict(species=cells["species"].iloc[0], study=study, outcome=outcome, phase=phase, cell_type=cell_type,
                         activation=activation_size(shift, spread),
                         n_uninjured_samples=cell_info["sample"][uninjured].nunique(),
                         n_injured_samples=cells["sample"].nunique(),
                         n_uninjured_cells=int(uninjured.sum()), n_injured_cells=int(injured.sum()),
                         shift=shift, spread=spread))
    return pd.DataFrame(rows)

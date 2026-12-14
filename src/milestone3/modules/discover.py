"""Discover (DisCoVR): a VAE that splits each cell into a shared part z and a condition-specific part w.

Our own PyTorch version of the model in Slavutsky, Beker, Blei and Dumitrascu (ICML 2026), reference code
github.com/Computational-Morphogenomics-Group/DISCoVeR (class NBDLVAE). Here the condition is the species
(zebrafish or mouse), so z should hold what the two species share and w what is species-specific.

Other conditions can be chosen. The condition columns are what w holds and what the adversary removes from z; with
several columns (e.g. species and tissue) each gets its own one-hot input and its own adversary output, so the
effects stay separate (mouse and zebrafish heart share one "heart" input). Covariate columns are given to every
encoder and decoder (scVI-style batch correction), so z does not need to hold them, but they are not in w either:
    model = discover.Discover(condition_columns=["tissue_group"], covariate_columns=["species"])

    model = discover.Discover()
    model.fit(adata)                    # adata: matched genes, raw counts in layers["counts"], obs["species"]
    z = model.embed(adata)              # shared part, cells x LATENT_DIMENSIONS
    w = model.embed_specific(adata)     # species-specific part
    expression = model.decode(z, w)     # gene proportions per cell (decode(z) uses the shared part only)

The model:
    q(z | x)       encoder that sees the expression only; prior N(0, I)
    q(w | x, y)    encoder that also sees the species y; prior N(mean of z over species y in the minibatch, I)
    p(x | z, w)    negative binomial decoder, weight RECONSTRUCTION_WEIGHT
    p(x | z)       negative binomial decoder from z alone, weight SHARED_RECONSTRUCTION_WEIGHT
    adversary      small network that guesses the species from the z-only reconstruction. It is trained to
                   guess well, while the encoders and decoders are trained to make its guess uncertain.

The default weights are the paper's scRNA-seq weights (0.9, 0.1, 1e-4, 1e-4, 100). Minibatches are
species-balanced, so every minibatch has both species and the adversary's "cannot tell" answer is 50/50.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional
from scipy import sparse

# ---------------- settings ----------------
CONDITION_COLUMNS = ["species"]
COVARIATE_COLUMNS = []
LATENT_DIMENSIONS = 10          # size of z and of w (the same, so the prior of w can be a mean of z)
HIDDEN_UNITS = 256
HIDDEN_LAYERS = 2
DROPOUT = 0.1
RECONSTRUCTION_WEIGHT = 0.9
SHARED_RECONSTRUCTION_WEIGHT = 0.1
KL_SHARED_WEIGHT = 1e-4
KL_SPECIFIC_WEIGHT = 1e-4
ADVERSARY_WEIGHT = 100.0
ADVERSARY_HIDDEN_UNITS = 128
ADVERSARY_STEPS = 5             # adversary updates per minibatch (paper: 1); 5 removed species from z best in test_discover
LEARNING_RATE = 1e-3
ADVERSARY_LEARNING_RATE = 1e-3
BATCH_SIZE = 512
MAX_EPOCHS = 100
PATIENCE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- network pieces ----------------
def hidden_layers(inputs):
    layers = []
    for _ in range(HIDDEN_LAYERS):
        layers += [nn.Linear(inputs, HIDDEN_UNITS), nn.BatchNorm1d(HIDDEN_UNITS), nn.ReLU(), nn.Dropout(DROPOUT)]
        inputs = HIDDEN_UNITS
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.body = hidden_layers(inputs)
        self.mean = nn.Linear(HIDDEN_UNITS, LATENT_DIMENSIONS)
        self.log_variance = nn.Linear(HIDDEN_UNITS, LATENT_DIMENSIONS)

    def forward(self, values):
        hidden = self.body(values)
        return self.mean(hidden), self.log_variance(hidden).clamp(-10, 10)


class Decoder(nn.Module):
    """Outputs gene proportions (they sum to 1 per cell); the negative binomial mean is cell total x proportion."""
    def __init__(self, inputs, number_of_genes):
        super().__init__()
        self.body = hidden_layers(inputs)
        self.output = nn.Linear(HIDDEN_UNITS, number_of_genes)

    def forward(self, latent):
        return functional.softmax(self.output(self.body(latent)), dim=-1)


def one_hot(codes, sizes):
    """codes: cells x columns of level numbers -> the one-hot vectors of all columns side by side."""
    parts = [functional.one_hot(codes[:, column], size).float() for column, size in enumerate(sizes)]
    return torch.cat(parts, dim=1) if parts else torch.zeros(len(codes), 0, device=codes.device)


class Network(nn.Module):
    """condition_sizes: number of levels of each condition column (an int for one column, as in the species model);
    covariate_sizes: number of levels of each covariate column."""
    def __init__(self, number_of_genes, condition_sizes, covariate_sizes=()):
        super().__init__()
        self.condition_sizes = [condition_sizes] if isinstance(condition_sizes, int) else list(condition_sizes)
        self.covariate_sizes = list(covariate_sizes)
        extra = sum(self.covariate_sizes)
        self.shared_encoder = Encoder(number_of_genes + extra)                                         # q(z | x, c)
        self.specific_encoder = Encoder(number_of_genes + sum(self.condition_sizes) + extra)           # q(w | x, y, c)
        self.full_decoder = Decoder(2 * LATENT_DIMENSIONS + extra, number_of_genes)                    # p(x | z, w, c)
        self.shared_decoder = Decoder(LATENT_DIMENSIONS + extra, number_of_genes)                      # p(x | z, c)
        self.log_inverse_dispersion = nn.Parameter(torch.full((number_of_genes,), float(np.log(10.0))))

    def covariates(self, covariate):
        return one_hot(covariate, self.covariate_sizes)

    def encode_shared(self, log_values, covariate):
        return self.shared_encoder(torch.cat([log_values, self.covariates(covariate)], dim=1))

    def encode(self, log_values, condition, covariate):
        shared_mean, shared_log_variance = self.encode_shared(log_values, covariate)
        specific_input = torch.cat([log_values, one_hot(condition, self.condition_sizes), self.covariates(covariate)], dim=1)
        specific_mean, specific_log_variance = self.specific_encoder(specific_input)
        return shared_mean, shared_log_variance, specific_mean, specific_log_variance

    def decode_shared(self, shared, covariate):
        return self.shared_decoder(torch.cat([shared, self.covariates(covariate)], dim=1))

    def decode_full(self, shared, specific, covariate):
        return self.full_decoder(torch.cat([shared, specific, self.covariates(covariate)], dim=1))


class Adversary(nn.Module):
    """Guesses every condition column at once: one block of outputs per column."""
    def __init__(self, number_of_genes, condition_sizes):
        super().__init__()
        self.condition_sizes = [condition_sizes] if isinstance(condition_sizes, int) else list(condition_sizes)
        self.network = nn.Sequential(nn.Linear(number_of_genes, ADVERSARY_HIDDEN_UNITS), nn.ReLU(),
                                     nn.Linear(ADVERSARY_HIDDEN_UNITS, sum(self.condition_sizes)))

    def forward(self, values):
        """A list with the guesses (logits) for each condition column."""
        return list(torch.split(self.network(values), self.condition_sizes, dim=1))

    def loss(self, values, condition):
        return sum(functional.cross_entropy(logits, condition[:, column])
                   for column, logits in enumerate(self(values)))


# ---------------- loss ----------------
def log_normalise(counts):
    totals = counts.sum(dim=1, keepdim=True).clamp_min(1.0)
    return torch.log1p(counts / totals * 1e4), totals


def negative_binomial_loss(counts, mean, inverse_dispersion):
    """-log NB(counts; mean, inverse dispersion), summed over genes."""
    small = 1e-8
    log_likelihood = (torch.lgamma(counts + inverse_dispersion) - torch.lgamma(inverse_dispersion)
                      - torch.lgamma(counts + 1)
                      + inverse_dispersion * (torch.log(inverse_dispersion + small)
                                              - torch.log(inverse_dispersion + mean + small))
                      + counts * (torch.log(mean + small) - torch.log(inverse_dispersion + mean + small)))
    return -log_likelihood.sum(dim=1)


def kl_divergence(mean, log_variance, prior_mean=None):
    if prior_mean is None:
        prior_mean = torch.zeros_like(mean)
    return 0.5 * (log_variance.exp() + (mean - prior_mean) ** 2 - 1 - log_variance).sum(dim=1)


def condition_means(latent, condition, number_of_conditions):
    """Mean of z over the minibatch cells of each condition (the prior mean of w), returned for every cell."""
    means = torch.zeros(number_of_conditions, latent.shape[1], device=latent.device)
    for value in range(number_of_conditions):
        chosen = condition == value
        if chosen.any():
            means[value] = latent[chosen].mean(dim=0)
    return means[condition]


def adversary_input(proportions):
    return torch.log1p(proportions * 1e4)


def losses(network, adversary, counts, condition, covariate, group, number_of_groups, sample=True):
    """condition, covariate: cells x columns of level numbers; group: one number per combination of the condition
    levels (the prior of w is centred on the mean z of the cell's group)."""
    log_values, totals = log_normalise(counts)
    shared_mean, shared_log_variance, specific_mean, specific_log_variance = network.encode(log_values, condition,
                                                                                            covariate)
    shared = shared_mean + torch.randn_like(shared_mean) * (0.5 * shared_log_variance).exp() if sample else shared_mean
    specific = (specific_mean + torch.randn_like(specific_mean) * (0.5 * specific_log_variance).exp()
                if sample else specific_mean)
    inverse_dispersion = network.log_inverse_dispersion.exp()

    full_proportions = network.decode_full(shared, specific, covariate)
    shared_proportions = network.decode_shared(shared, covariate)
    full_loss = negative_binomial_loss(counts, totals * full_proportions, inverse_dispersion)
    shared_loss = negative_binomial_loss(counts, totals * shared_proportions, inverse_dispersion)
    kl_shared = kl_divergence(shared_mean, shared_log_variance)
    kl_specific = kl_divergence(specific_mean, specific_log_variance,
                                condition_means(shared, group, number_of_groups))

    # entropy of the adversary's guess, summed over the condition columns
    entropy, accuracy = 0.0, 0.0
    for column, logits in enumerate(adversary(adversary_input(shared_proportions))):
        guesses = functional.softmax(logits, dim=1)
        entropy = entropy - (guesses * torch.log(guesses + 1e-8)).sum(dim=1)
        accuracy = accuracy + (guesses.argmax(dim=1) == condition[:, column]).float().mean() / condition.shape[1]
    elbo_part = (RECONSTRUCTION_WEIGHT * full_loss + SHARED_RECONSTRUCTION_WEIGHT * shared_loss
                 + KL_SHARED_WEIGHT * kl_shared + KL_SPECIFIC_WEIGHT * kl_specific)
    return dict(loss=(elbo_part - ADVERSARY_WEIGHT * entropy).mean(), elbo_part=elbo_part.mean(),
                full_loss=full_loss.mean(), shared_loss=shared_loss.mean(), entropy=entropy.mean(),
                adversary_accuracy=accuracy)


def batch_tensor(matrix, rows):
    return torch.tensor(matrix[rows].toarray(), dtype=torch.float32, device=DEVICE)


# ---------------- the model ----------------
class Discover:
    name = "discover"
    can_decode = True

    def __init__(self, condition_columns=None, covariate_columns=None):
        self.condition_columns = list(condition_columns or CONDITION_COLUMNS)
        self.covariate_columns = list(covariate_columns if covariate_columns is not None else COVARIATE_COLUMNS)
        self.levels = {}         # column -> sorted level names (set by fit)

    def codes(self, obs, columns):
        """cells x columns of level numbers."""
        values = [obs[column].astype(str).map({name: number for number, name in enumerate(self.levels[column])})
                  for column in columns]
        if any(value.isna().any() for value in values):
            raise ValueError(f"unknown level in {columns}; the model knows {[self.levels[c] for c in columns]}")
        return np.stack([value.to_numpy(dtype=int) for value in values], axis=1) if columns else np.zeros((len(obs), 0), int)

    def labels(self, obs):
        """Tensors of the condition and covariate numbers of every cell."""
        return (torch.tensor(self.codes(obs, self.condition_columns), device=DEVICE),
                torch.tensor(self.codes(obs, self.covariate_columns), device=DEVICE))

    def fit(self, adata, seed=0):
        """Algorithm 1 of the paper: for every minibatch, one adversary step, then one encoder/decoder step."""
        torch.manual_seed(seed)
        random = np.random.default_rng(seed)
        self.genes = list(adata.var_names)
        for column in self.condition_columns + self.covariate_columns:
            self.levels[column] = sorted(adata.obs[column].astype(str).unique())
        self.conditions = self.levels[self.condition_columns[0]]
        matrix = sparse.csr_matrix(adata.layers["counts"], dtype=np.float32)
        condition_tensor, covariate_tensor = self.labels(adata.obs)
        # group = combination of the condition levels (e.g. mouse heart): balanced sampling and the prior of w
        group = pd.factorize(pd.Series([tuple(row) for row in self.codes(adata.obs, self.condition_columns)]))[0]
        self.number_of_groups = int(group.max()) + 1
        group_tensor = torch.tensor(group, device=DEVICE)
        print(f"  conditions {self.condition_columns} ({self.number_of_groups} combinations), "
              f"covariates {self.covariate_columns}")

        order = random.permutation(adata.n_obs)
        number_validation = max(int(0.1 * adata.n_obs), 2)
        validation_rows, training_rows = order[:number_validation], order[number_validation:]
        # condition-balanced sampling: each cell is drawn with weight 1 / (cells of its condition combination)
        weights = 1.0 / np.bincount(group[training_rows])[group[training_rows]]
        weights = weights / weights.sum()

        condition_sizes = [len(self.levels[column]) for column in self.condition_columns]
        covariate_sizes = [len(self.levels[column]) for column in self.covariate_columns]
        self.network = Network(len(self.genes), condition_sizes, covariate_sizes).to(DEVICE)
        self.adversary = Adversary(len(self.genes), condition_sizes).to(DEVICE)
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=LEARNING_RATE)
        adversary_optimizer = torch.optim.AdamW(self.adversary.parameters(), lr=ADVERSARY_LEARNING_RATE)

        best_loss, best_weights, epochs_without_improvement = np.inf, None, 0
        history = []
        for epoch in range(MAX_EPOCHS):
            self.network.train()
            self.adversary.train()
            epoch_rows = random.choice(training_rows, size=len(training_rows), replace=True, p=weights)
            log = []
            for start in range(0, len(epoch_rows), BATCH_SIZE):
                rows = epoch_rows[start:start + BATCH_SIZE]
                if len(rows) < 8:
                    continue
                counts, batch_condition = batch_tensor(matrix, rows), condition_tensor[rows]
                batch_covariate, batch_group = covariate_tensor[rows], group_tensor[rows]

                # (1) adversary step: learn to tell the conditions apart from the z-only reconstruction
                with torch.no_grad():
                    log_values, _ = log_normalise(counts)
                    mean, log_variance = self.network.encode_shared(log_values, batch_covariate)
                    shared = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                    adversary_values = adversary_input(self.network.decode_shared(shared, batch_covariate))
                for _ in range(ADVERSARY_STEPS):
                    adversary_loss = self.adversary.loss(adversary_values, batch_condition)
                    adversary_optimizer.zero_grad()
                    adversary_loss.backward()
                    adversary_optimizer.step()

                # (2) encoder/decoder step: reconstruct well and make the adversary unsure
                for parameter in self.adversary.parameters():
                    parameter.requires_grad_(False)
                result = losses(self.network, self.adversary, counts, batch_condition, batch_covariate, batch_group,
                                self.number_of_groups)
                optimizer.zero_grad()
                result["loss"].backward()
                optimizer.step()
                for parameter in self.adversary.parameters():
                    parameter.requires_grad_(True)
                log.append([result["full_loss"].item(), result["shared_loss"].item(),
                            result["adversary_accuracy"].item()])

            validation_loss, validation_accuracy = self.validation(matrix, condition_tensor, covariate_tensor,
                                                                   group_tensor, validation_rows)
            full_loss, shared_loss, adversary_accuracy = np.mean(log, axis=0)
            history.append(dict(epoch=epoch, validation_loss=validation_loss, full_loss=full_loss,
                                shared_loss=shared_loss, adversary_accuracy=adversary_accuracy,
                                adversary_accuracy_validation=validation_accuracy))
            print(f"  epoch {epoch:3d}  validation loss {validation_loss:9.2f}  "
                  f"adversary accuracy {adversary_accuracy:.2f} (validation {validation_accuracy:.2f})")
            if validation_loss < best_loss - 1e-2:
                best_loss, epochs_without_improvement = validation_loss, 0
                best_weights = ({key: value.detach().clone() for key, value in self.network.state_dict().items()},
                                {key: value.detach().clone() for key, value in self.adversary.state_dict().items()})
            else:
                epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print(f"  stopped at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break
        self.network.load_state_dict(best_weights[0])
        self.adversary.load_state_dict(best_weights[1])
        self.network.eval()
        self.adversary.eval()
        self.history = pd.DataFrame(history)
        return self

    @torch.no_grad()
    def validation(self, matrix, condition_tensor, covariate_tensor, group_tensor, rows):
        self.network.eval()
        self.adversary.eval()
        total_loss, total_accuracy = 0.0, 0.0
        for start in range(0, len(rows), 2048):
            chunk = rows[start:start + 2048]
            result = losses(self.network, self.adversary, batch_tensor(matrix, chunk), condition_tensor[chunk],
                            covariate_tensor[chunk], group_tensor[chunk], self.number_of_groups)
            total_loss += result["elbo_part"].item() * len(chunk)
            total_accuracy += result["adversary_accuracy"].item() * len(chunk)
        return total_loss / len(rows), total_accuracy / len(rows)

    @torch.no_grad()
    def encode_all(self, adata):
        self.network.eval()
        matrix = sparse.csr_matrix(adata[:, self.genes].layers["counts"], dtype=np.float32)
        condition, covariate = self.labels(adata.obs)
        shared, specific = [], []
        for start in range(0, matrix.shape[0], 4096):
            rows = np.arange(start, min(start + 4096, matrix.shape[0]))
            log_values, _ = log_normalise(batch_tensor(matrix, rows))
            shared_mean, _, specific_mean, _ = self.network.encode(log_values, condition[rows], covariate[rows])
            shared.append(shared_mean.cpu())
            specific.append(specific_mean.cpu())
        return torch.cat(shared).numpy(), torch.cat(specific).numpy()

    def embed(self, adata):
        """Shared part z of every cell."""
        return self.encode_all(adata)[0]

    def embed_specific(self, adata):
        """Condition-specific part w of every cell."""
        return self.encode_all(adata)[1]

    @torch.no_grad()
    def decode(self, shared, specific=None, obs=None):
        """Gene proportions from z alone, or from z and w together. A model with covariates needs obs (the cells'
        covariate columns, one row per row of shared)."""
        shared = torch.tensor(shared, dtype=torch.float32, device=DEVICE)
        if self.covariate_columns:
            covariate = torch.tensor(self.codes(obs, self.covariate_columns), device=DEVICE)
        else:
            covariate = torch.zeros(len(shared), 0, dtype=torch.long, device=DEVICE)
        if specific is None:
            return self.network.decode_shared(shared, covariate).cpu().numpy()
        specific = torch.tensor(specific, dtype=torch.float32, device=DEVICE)
        return self.network.decode_full(shared, specific, covariate).cpu().numpy()

    # ---------------- saving ----------------
    def save(self, path):
        torch.save(dict(genes=self.genes, condition_columns=self.condition_columns,
                        covariate_columns=self.covariate_columns, levels=self.levels,
                        number_of_groups=self.number_of_groups, history=self.history,
                        weights=self.network.state_dict(), adversary_weights=self.adversary.state_dict()), path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=False)
        model = cls(saved["condition_columns"], saved["covariate_columns"])
        model.genes, model.levels, model.history = saved["genes"], saved["levels"], saved["history"]
        model.number_of_groups = saved["number_of_groups"]
        model.conditions = model.levels[model.condition_columns[0]]
        condition_sizes = [len(model.levels[column]) for column in model.condition_columns]
        covariate_sizes = [len(model.levels[column]) for column in model.covariate_columns]
        model.network = Network(len(model.genes), condition_sizes, covariate_sizes).to(DEVICE)
        model.network.load_state_dict(saved["weights"])
        model.adversary = Adversary(len(model.genes), condition_sizes).to(DEVICE)
        model.adversary.load_state_dict(saved["adversary_weights"])
        model.network.eval()
        model.adversary.eval()
        return model

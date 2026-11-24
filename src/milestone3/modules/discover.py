"""Discover (DisCoVR): a VAE that splits each cell into a shared part z and a condition-specific part w.

Our own PyTorch version of the model in Slavutsky, Beker, Blei and Dumitrascu (ICML 2026), reference code
github.com/Computational-Morphogenomics-Group/DISCoVeR (class NBDLVAE). Here the condition is the species
(zebrafish or mouse), so z should hold what the two species share and w what is species-specific.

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
CONDITION_COLUMN = "species"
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


class Network(nn.Module):
    def __init__(self, number_of_genes, number_of_conditions):
        super().__init__()
        self.number_of_conditions = number_of_conditions
        self.shared_encoder = Encoder(number_of_genes)                                # q(z | x)
        self.specific_encoder = Encoder(number_of_genes + number_of_conditions)       # q(w | x, y)
        self.full_decoder = Decoder(2 * LATENT_DIMENSIONS, number_of_genes)           # p(x | z, w)
        self.shared_decoder = Decoder(LATENT_DIMENSIONS, number_of_genes)             # p(x | z)
        self.log_inverse_dispersion = nn.Parameter(torch.full((number_of_genes,), float(np.log(10.0))))

    def encode(self, log_values, condition):
        shared_mean, shared_log_variance = self.shared_encoder(log_values)
        one_hot = functional.one_hot(condition, self.number_of_conditions).float()
        specific_mean, specific_log_variance = self.specific_encoder(torch.cat([log_values, one_hot], dim=1))
        return shared_mean, shared_log_variance, specific_mean, specific_log_variance


class Adversary(nn.Module):
    def __init__(self, number_of_genes, number_of_conditions):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(number_of_genes, ADVERSARY_HIDDEN_UNITS), nn.ReLU(),
                                     nn.Linear(ADVERSARY_HIDDEN_UNITS, number_of_conditions))

    def forward(self, values):
        return self.network(values)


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


def losses(network, adversary, counts, condition, sample=True):
    log_values, totals = log_normalise(counts)
    shared_mean, shared_log_variance, specific_mean, specific_log_variance = network.encode(log_values, condition)
    shared = shared_mean + torch.randn_like(shared_mean) * (0.5 * shared_log_variance).exp() if sample else shared_mean
    specific = (specific_mean + torch.randn_like(specific_mean) * (0.5 * specific_log_variance).exp()
                if sample else specific_mean)
    inverse_dispersion = network.log_inverse_dispersion.exp()

    full_proportions = network.full_decoder(torch.cat([shared, specific], dim=1))
    shared_proportions = network.shared_decoder(shared)
    full_loss = negative_binomial_loss(counts, totals * full_proportions, inverse_dispersion)
    shared_loss = negative_binomial_loss(counts, totals * shared_proportions, inverse_dispersion)
    kl_shared = kl_divergence(shared_mean, shared_log_variance)
    kl_specific = kl_divergence(specific_mean, specific_log_variance,
                                condition_means(shared, condition, network.number_of_conditions))

    guesses = functional.softmax(adversary(adversary_input(shared_proportions)), dim=1)
    entropy = -(guesses * torch.log(guesses + 1e-8)).sum(dim=1)
    elbo_part = (RECONSTRUCTION_WEIGHT * full_loss + SHARED_RECONSTRUCTION_WEIGHT * shared_loss
                 + KL_SHARED_WEIGHT * kl_shared + KL_SPECIFIC_WEIGHT * kl_specific)
    return dict(loss=(elbo_part - ADVERSARY_WEIGHT * entropy).mean(), elbo_part=elbo_part.mean(),
                full_loss=full_loss.mean(), shared_loss=shared_loss.mean(), entropy=entropy.mean(),
                adversary_accuracy=(guesses.argmax(dim=1) == condition).float().mean())


def batch_tensor(matrix, rows):
    return torch.tensor(matrix[rows].toarray(), dtype=torch.float32, device=DEVICE)


# ---------------- the model ----------------
class Discover:
    name = "discover"
    can_decode = True

    def fit(self, adata, seed=0):
        """Algorithm 1 of the paper: for every minibatch, one adversary step, then one encoder/decoder step."""
        torch.manual_seed(seed)
        random = np.random.default_rng(seed)
        self.genes = list(adata.var_names)
        self.conditions = sorted(adata.obs[CONDITION_COLUMN].astype(str).unique())
        matrix = sparse.csr_matrix(adata.layers["counts"], dtype=np.float32)
        condition = self.condition_numbers(adata)
        condition_tensor = torch.tensor(condition, device=DEVICE)

        order = random.permutation(adata.n_obs)
        number_validation = max(int(0.1 * adata.n_obs), 2)
        validation_rows, training_rows = order[:number_validation], order[number_validation:]
        # species-balanced sampling: each cell is drawn with weight 1 / (cells of its species)
        weights = 1.0 / np.bincount(condition[training_rows])[condition[training_rows]]
        weights = weights / weights.sum()

        self.network = Network(len(self.genes), len(self.conditions)).to(DEVICE)
        self.adversary = Adversary(len(self.genes), len(self.conditions)).to(DEVICE)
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

                # (1) adversary step: learn to tell the species apart from the z-only reconstruction
                with torch.no_grad():
                    log_values, _ = log_normalise(counts)
                    mean, log_variance = self.network.shared_encoder(log_values)
                    shared = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
                    adversary_values = adversary_input(self.network.shared_decoder(shared))
                for _ in range(ADVERSARY_STEPS):
                    adversary_loss = functional.cross_entropy(self.adversary(adversary_values), batch_condition)
                    adversary_optimizer.zero_grad()
                    adversary_loss.backward()
                    adversary_optimizer.step()

                # (2) encoder/decoder step: reconstruct well and make the adversary unsure
                for parameter in self.adversary.parameters():
                    parameter.requires_grad_(False)
                result = losses(self.network, self.adversary, counts, batch_condition)
                optimizer.zero_grad()
                result["loss"].backward()
                optimizer.step()
                for parameter in self.adversary.parameters():
                    parameter.requires_grad_(True)
                log.append([result["full_loss"].item(), result["shared_loss"].item(),
                            result["adversary_accuracy"].item()])

            validation_loss, validation_accuracy = self.validation(matrix, condition_tensor, validation_rows)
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

    def condition_numbers(self, adata):
        return adata.obs[CONDITION_COLUMN].astype(str).map({name: number for number, name in
                                                            enumerate(self.conditions)}).to_numpy()

    @torch.no_grad()
    def validation(self, matrix, condition_tensor, rows):
        self.network.eval()
        self.adversary.eval()
        total_loss, total_accuracy = 0.0, 0.0
        for start in range(0, len(rows), 2048):
            chunk = rows[start:start + 2048]
            result = losses(self.network, self.adversary, batch_tensor(matrix, chunk), condition_tensor[chunk])
            total_loss += result["elbo_part"].item() * len(chunk)
            total_accuracy += result["adversary_accuracy"].item() * len(chunk)
        return total_loss / len(rows), total_accuracy / len(rows)

    @torch.no_grad()
    def encode_all(self, adata):
        self.network.eval()
        matrix = sparse.csr_matrix(adata[:, self.genes].layers["counts"], dtype=np.float32)
        condition = torch.tensor(self.condition_numbers(adata), device=DEVICE)
        shared, specific = [], []
        for start in range(0, matrix.shape[0], 4096):
            rows = np.arange(start, min(start + 4096, matrix.shape[0]))
            log_values, _ = log_normalise(batch_tensor(matrix, rows))
            shared_mean, _, specific_mean, _ = self.network.encode(log_values, condition[rows])
            shared.append(shared_mean.cpu())
            specific.append(specific_mean.cpu())
        return torch.cat(shared).numpy(), torch.cat(specific).numpy()

    def embed(self, adata):
        """Shared part z of every cell."""
        return self.encode_all(adata)[0]

    def embed_specific(self, adata):
        """Species-specific part w of every cell."""
        return self.encode_all(adata)[1]

    @torch.no_grad()
    def decode(self, shared, specific=None):
        """Gene proportions from z alone, or from z and w together."""
        shared = torch.tensor(shared, dtype=torch.float32, device=DEVICE)
        if specific is None:
            return self.network.shared_decoder(shared).cpu().numpy()
        specific = torch.tensor(specific, dtype=torch.float32, device=DEVICE)
        return self.network.full_decoder(torch.cat([shared, specific], dim=1)).cpu().numpy()

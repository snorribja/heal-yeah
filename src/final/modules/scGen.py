"""scGen: a variational autoencoder (VAE) whose latent space is used to measure and predict the injury response.

Our own PyTorch version of scGen (Lotfollahi et al. 2019) with the scgen package's defaults:
two hidden layers of 800 units, 100 latent dimensions, KL weight 5e-5, trained on log-normalised values.

    model = scGen.ScGen()
    model.fit(adata)                           # learns from adata.X (log-normalised values)
    latent = model.embed(adata)                # cells x 100
    expression = model.decode(latent)          # back to log-normalised values per gene

The injury response is the shift between the average latent position of injured and uninjured cells:

    shift = scGen.injury_shift(latent, adata.obs)             # one vector, every sample weighted equally
    predicted = scGen.predict_injured(model, uninjured_adata, shift)   # scGen's prediction for those cells

plot_latent_shift() draws one cell type of one study in the latent space, uninjured next to injured with the
shift as an arrow (Figure 3 of the Milestone 2 report).
"""
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from torch import nn
from scipy import sparse

# ---------------- settings (scgen package defaults) ----------------
HIDDEN_UNITS = 800
LATENT_DIMENSIONS = 100
DROPOUT = 0.2
KL_WEIGHT = 5e-5
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10                 # stop when the validation loss has not improved for this many epochs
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
                if len(rows) < 2:                       # batch normalisation needs at least 2 cells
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
        """Latent mean of every cell (cells x LATENT_DIMENSIONS)."""
        self.network.eval()
        matrix = sparse.csr_matrix(adata[:, self.genes].X, dtype=np.float32)
        latent = [self.network.encode(batch_tensor(matrix, np.arange(start, min(start + 4096, matrix.shape[0]))))[0]
                  for start in range(0, matrix.shape[0], 4096)]
        return torch.cat(latent).cpu().numpy()

    @torch.no_grad()
    def decode(self, latent):
        self.network.eval()
        return self.network.decoder(torch.tensor(latent, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    # ---------------- saving ----------------
    def save(self, path):
        torch.save(dict(genes=self.genes, history=self.history, weights=self.network.state_dict()), path)

    @classmethod
    def load(cls, path):
        saved = torch.load(path, weights_only=False)
        model = cls()
        model.genes, model.history = saved["genes"], saved["history"]
        model.network = Network(len(model.genes)).to(DEVICE)
        model.network.load_state_dict(saved["weights"])
        model.network.eval()
        return model


# ---------------- the injury response ----------------
def sample_means(latent, samples):
    """Average latent position of each sample (so every sample counts once, whatever its size)."""
    return pd.DataFrame(latent).groupby(np.asarray(samples)).mean()


def injury_shift(latent, cell_info):
    """Average injured sample minus average uninjured sample, in the latent space.

    cell_info needs the columns "injured" (True/False) and "sample".
    """
    injured = cell_info["injured"].astype(bool).to_numpy()
    injured_mean = sample_means(latent[injured], cell_info["sample"][injured]).mean()
    uninjured_mean = sample_means(latent[~injured], cell_info["sample"][~injured]).mean()
    return (injured_mean - uninjured_mean).to_numpy()


def predict_injured(model, uninjured_adata, shift):
    """scGen's prediction: move uninjured cells by the shift in the latent space and decode them."""
    return model.decode(model.embed(uninjured_adata) + shift)


# ---------------- figure: the shift in the latent space ----------------
def latent_plane(latent, cell_info, cell_type, study, outcome):
    """Puts the cells of one cell type, study and outcome on a 2-D plane of the latent space.

    x = along the injury shift; y = the main direction of the uninjured cells at right angles to the shift.
    Both are centred on the average uninjured sample. Uninjured cells come from the same uninjured group(s)
    as the injured cells (e.g. P1 hearts for the P1 injured hearts).
    """
    is_type = (cell_info["cell_type"] == cell_type).to_numpy() & (cell_info["study"] == study).to_numpy()
    injured = is_type & cell_info["injured"].astype(bool).to_numpy() & (cell_info["outcome"] == outcome).to_numpy()
    groups = cell_info["group"][injured].unique()
    uninjured = is_type & ~cell_info["injured"].astype(bool).to_numpy() & cell_info["group"].isin(groups).to_numpy()
    if injured.sum() < 3 or uninjured.sum() < 3:
        raise ValueError(f"not enough {cell_type} cells in {study} ({outcome}): {injured.sum()} injured, {uninjured.sum()} uninjured")

    both = injured | uninjured
    shift = injury_shift(latent[both], cell_info[both])
    centre = sample_means(latent[uninjured], cell_info["sample"][uninjured]).mean().to_numpy()
    along_shift = shift / np.linalg.norm(shift)
    rest = latent[uninjured] - centre
    rest = rest - np.outer(rest @ along_shift, along_shift)
    across_shift = np.linalg.svd(rest, full_matrices=False)[2][0]     # first principal component of what is left

    plane = np.vstack([along_shift, across_shift]).T
    return dict(uninjured=(latent[uninjured] - centre) @ plane, injured=(latent[injured] - centre) @ plane,
                shift=shift @ plane, shift_size=float(np.linalg.norm(shift)))


def draw_ellipses(axis, points, color, filled, line_style="-"):
    """Ellipses at 1 and 2 standard deviations of a 2-D Gaussian fitted to the points."""
    values, vectors = np.linalg.eigh(np.cov(points.T))
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    centre = points.mean(axis=0)
    for number_of_sd, line_width in [(1, 1.5), (2, 1.0)]:
        width, height = 2 * number_of_sd * np.sqrt(values[1]), 2 * number_of_sd * np.sqrt(values[0])
        if filled and number_of_sd == 2:
            axis.add_patch(Ellipse(centre, width, height, angle=angle, facecolor=color, edgecolor="none", alpha=0.12))
        axis.add_patch(Ellipse(centre, width, height, angle=angle, facecolor="none", edgecolor=color,
                               linewidth=line_width, linestyle=line_style))


def plot_latent_shift(latent, cell_info, cell_type, study, outcome, title=None, file_path=None):
    """Uninjured cells (left) and injured cells with the injury shift (right), like Figure 3 of Milestone 2."""
    plane = latent_plane(latent, cell_info, cell_type, study, outcome)
    uninjured_color, injured_color = "#4c72b0", "#dd5a2b"
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)

    left.scatter(*plane["uninjured"].T, s=3, color=uninjured_color, alpha=0.35, rasterized=True)
    draw_ellipses(left, plane["uninjured"], uninjured_color, filled=True)
    left.set_title("Uninjured", color=uninjured_color, fontweight="bold")

    draw_ellipses(right, plane["uninjured"], uninjured_color, filled=False, line_style="--")
    right.scatter(*plane["injured"].T, s=3, color=injured_color, alpha=0.35, rasterized=True)
    draw_ellipses(right, plane["injured"], injured_color, filled=True)
    right.annotate("", xy=plane["shift"], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="black", linewidth=2.5))
    right.text(plane["shift"][0] / 2, plane["shift"][1] + 0.04 * np.ptp(plane["uninjured"][:, 1]),
               f"injury shift (size {plane['shift_size']:.1f})", ha="center", fontsize=8, fontweight="bold")
    right.scatter([plane["shift"][0]], [plane["shift"][1]], marker="X", s=110, color=injured_color, edgecolor="black", zorder=4)
    right.set_title("Injured (with the shift)", color=injured_color, fontweight="bold")

    for axis in (left, right):
        axis.scatter([0], [0], marker="X", s=110, color=uninjured_color, edgecolor="black", zorder=4)
        axis.axhline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.axvline(0, color="#dddddd", linewidth=0.6, zorder=0)
        axis.set_xlabel("latent axis along the injury shift")
    left.set_ylabel("latent axis at right angles to the shift")
    if title is None:
        title = f"{study}, {outcome}, {cell_type}"
    figure.suptitle(f"{title}\n(ellipses: 1 and 2 SD of a fitted 2-D Gaussian, about 39% and 86% of cells)", fontsize=10)
    figure.tight_layout()
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=200, bbox_inches="tight")
        print("Saved to", file_path)
    return figure


# ---------------- activation: how far each cell type moves after injury ----------------
PHASES = ["early", "mid", "late"]
MIN_CELLS = 20                # a cell type needs this many uninjured and injured cells in a group to be measured


def shift_and_spread(latent, cell_info, injured, uninjured):
    """Injury shift (samples weighted equally) and the cell-to-cell SD of the uninjured cells, per latent dimension."""
    both = injured | uninjured
    shift = injury_shift(latent[both], cell_info[both])
    spread = np.maximum(latent[uninjured].std(axis=0), 1e-3)
    return shift, spread


def activation_size(shift, spread):
    """Activation A: root mean square over latent dimensions of shift / SD (0 = no change)."""
    return float(np.sqrt(np.mean((shift / spread) ** 2)))


def activation_table(latent, cell_info):
    """Activation A for every study, outcome, injury phase and cell type (Figure 4 of Milestone 2).

    cell_info needs the columns species, study, group, outcome, phase, sample, injured and cell_type.
    Uninjured cells come from the same uninjured group(s) as the injured cells (e.g. P1 hearts for P1 injured hearts).
    Returns one row per group, with the shift and SD vectors kept for the regenerating vs scarring comparison.
    """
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


def regenerating_vs_scarring(activations):
    """Mouse only: activation of the average regenerating shift and of the average scarring shift, per cell type and phase.

    activation_difference is the activation of (regenerating shift - scarring shift): the regeneration-specific part.
    """
    mouse = activations[activations["species"] == "mouse"]
    rows = []
    for (cell_type, phase), group in mouse.groupby(["cell_type", "phase"]):
        regenerating = group[group["outcome"] == "regenerating"]
        scarring = group[group["outcome"] == "scarring"]
        if len(regenerating) == 0 or len(scarring) == 0:
            continue
        spread = np.mean(np.vstack(group["spread"]), axis=0)
        shift_regenerating = np.mean(np.vstack(regenerating["shift"]), axis=0)
        shift_scarring = np.mean(np.vstack(scarring["shift"]), axis=0)
        rows.append(dict(cell_type=cell_type, phase=phase,
                         activation_regenerating=activation_size(shift_regenerating, spread),
                         activation_scarring=activation_size(shift_scarring, spread),
                         activation_difference=activation_size(shift_regenerating - shift_scarring, spread),
                         regenerating_studies=", ".join(regenerating["study"]), scarring_studies=", ".join(scarring["study"])))
    return pd.DataFrame(rows)


def save_figure(figure, file_path):
    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(file_path, dpi=200, bbox_inches="tight")
        print("Saved to", file_path)


def plot_activation(activations, arm_names, file_path=None, title="Activation after injury, per study, outcome and phase"):
    """Heatmap of activation A per cell type (rows) and study, outcome and phase (columns), like Figure 4 of Milestone 2.

    arm_names: (study, outcome) -> short name, e.g. scCODA.ARM_NAMES. Numbers in italics: fewer than 2 uninjured or
    2 injured samples, so only descriptive.
    """
    table = activations.copy()
    table["condition"] = table["species"] + "_" + table["outcome"]
    condition_order = ["zebrafish_regenerating", "mouse_regenerating", "mouse_scarring"]
    table["column"] = [f"{arm_names.get((study, outcome), study)}\n{phase}"
                       for study, outcome, phase in zip(table["study"], table["outcome"], table["phase"])]
    table["order"] = list(zip(table["condition"].map(condition_order.index), table["study"],
                              table["phase"].map(PHASES.index)))
    columns = table.sort_values("order").drop_duplicates("column")
    column_order, conditions = list(columns["column"]), list(columns["condition"])
    cell_types = sorted(table["cell_type"].unique())
    values = table.pivot_table(index="cell_type", columns="column", values="activation").reindex(index=cell_types, columns=column_order)
    enough = (table.assign(enough=(table["n_uninjured_samples"] >= 2) & (table["n_injured_samples"] >= 2))
              .pivot_table(index="cell_type", columns="column", values="enough", aggfunc="first")
              .reindex(index=cell_types, columns=column_order))

    figure, axis = plt.subplots(figsize=(0.5 * len(column_order) + 4, 0.45 * len(cell_types) + 3))
    color_map = plt.get_cmap("Blues").copy()
    color_map.set_bad("white")
    top = np.nanpercentile(values.values, 98)
    image = axis.imshow(np.ma.masked_invalid(values.values), cmap=color_map, vmin=0, vmax=top, aspect="auto")
    for row in range(len(cell_types)):
        for column in range(len(column_order)):
            value = values.iat[row, column]
            if np.isnan(value):
                continue
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                      color="white" if value > 0.6 * top else "black",
                      style="normal" if enough.iat[row, column] == True else "italic")
    axis.set_xticks(range(len(column_order)), column_order, rotation=90, fontsize=7.5)
    axis.set_yticks(range(len(cell_types)), cell_types, fontsize=8)
    start = 0
    titles = {"zebrafish_regenerating": "Zebrafish\nregenerating", "mouse_regenerating": "Mouse\nregenerating",
              "mouse_scarring": "Mouse\nscarring"}
    for number in range(1, len(conditions) + 1):
        if number == len(conditions) or conditions[number] != conditions[start]:
            if number < len(conditions):
                axis.axvline(number - 0.5, color="#555555", linewidth=1)
            axis.text((start + number - 1) / 2, -0.7, titles.get(conditions[start], conditions[start]),
                      ha="center", va="bottom", fontsize=8, fontweight="bold")
            start = number
    figure.colorbar(image, ax=axis, fraction=0.03, pad=0.02, label="activation A (latent shift / cell SD)")
    axis.set_title(title, loc="left", fontweight="bold", pad=36)
    save_figure(figure, file_path)
    return figure


def plot_regenerating_vs_scarring(comparison, file_path=None,
                                  title="Mouse: regenerating vs scarring (number = activation of the difference)"):
    """Mouse regenerating (blue) vs scarring (orange) activation per cell type and phase, like Figure 5 of Milestone 2.

    The number above each pair is the activation of the regenerating minus scarring shift.
    """
    table = comparison.copy()
    table["phase_order"] = table["phase"].map(PHASES.index)
    table = table.sort_values(["cell_type", "phase_order"]).reset_index(drop=True)
    x = np.arange(len(table))
    figure, axis = plt.subplots(figsize=(0.45 * len(table) + 3, 4))
    axis.vlines(x, table[["activation_regenerating", "activation_scarring"]].min(axis=1),
                table[["activation_regenerating", "activation_scarring"]].max(axis=1), color="#bbbbbb", linewidth=2)
    axis.scatter(x, table["activation_regenerating"], color="#2f6fbf", s=40, zorder=3, label="Regenerating")
    axis.scatter(x, table["activation_scarring"], color="#c8632b", s=40, zorder=3, label="Scarring")
    top = table[["activation_regenerating", "activation_scarring"]].max().max() * 1.12
    for position, value in zip(x, table["activation_difference"]):
        axis.text(position, top, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    axis.set_xticks(x, table["phase"], fontsize=8)
    for cell_type, rows in table.groupby("cell_type", sort=False):
        first, last = rows.index.min(), rows.index.max()
        # slanted, so the names of neighbouring cell types with a single phase do not run into each other
        axis.text((first + last) / 2, -0.14, cell_type, transform=axis.get_xaxis_transform(), ha="right", va="top",
                  rotation=30, rotation_mode="anchor", fontsize=8)
        if first > 0:
            axis.axvline(first - 0.5, color="#dddddd", linewidth=0.8)
    axis.set_xlim(-0.6, len(table) - 0.4)
    axis.set_ylim(0, top * 1.15)
    axis.set_ylabel("activation A")
    axis.grid(axis="y", color="#eeeeee")
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=8)
    axis.set_title(title, loc="left", fontweight="bold", fontsize=9, pad=10)
    save_figure(figure, file_path)
    return figure

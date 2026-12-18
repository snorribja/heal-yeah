## DisCoVR for cross-species comparison of injury responses

DisCoVR is a variational autoencoder that learns two low-dimensional representations of each cell. The **shared representation** (*z*) is trained to capture expression patterns that can be compared across conditions. The **condition-aware representation** (*w*) helps capture additional variation associated with the condition. In our analysis, the condition is **species** (mouse or zebrafish). We train the model on single-cell RNA sequencing profiles aligned using orthologous genes, then use the shared space to compare how the same cell type responds to injury across species. [Slavutsky et al., *Variational Learning of Disentangled Representations*](https://arxiv.org/html/2506.17182v3)

For a cell with log-normalized expression *x* and species label *y*, two encoders estimate Gaussian distributions over its latent coordinates. The shared encoder receives expression alone, and the condition-aware encoder also receives the species label.

**Shared encoder** z ∼ q(z | x)

**Condition-aware encoder** w ∼ q(w | x, y)

One decoder reconstructs expression using *z* alone, and a second uses both *z* and *w*. In our implementation, both decoders output gene proportions. For a cell with total count *s* and predicted proportion π(g) for gene *g*, the negative binomial count model has mean μ(g) = s × π(g). The shared reconstruction keeps *z* informative about expression, while the joint reconstruction gives *w* a role in explaining additional variation.

In our implementation of DisCoVR, we train a classifier to predict species from the shared reconstruction by minimizing cross-entropy. With the classifier held fixed, we update the encoder and decoders by minimizing the following loss.

**L = α L(joint) + β L(shared) + γ KL(z) + δ KL(w) − λ H(ŷ)**

The first two terms are negative binomial reconstruction losses. The KL divergence terms regularize the two encoder distributions toward their Gaussian priors. The term H(ŷ) is the entropy of the classifier’s predicted species probabilities. The negative entropy term encourages the autoencoder to produce shared reconstructions for which the classifier assigns more nearly equal probabilities to mouse and zebrafish.

The five coefficients control how much each term contributes to the loss. In our implementation, the default weights are α = 0.9 for joint reconstruction, β = 0.1 for shared reconstruction, γ = 10⁻⁴ for the KL penalty on *z*, δ = 10⁻⁴ for the KL penalty on *w*, and λ = 100 for the classifier entropy term.

To compare injury responses, we calculate the change in mean shared coordinates from matched uninjured controls to injured cells for each cell type, study, healing outcome, and injury phase. We scale each coordinate by its standard deviation among the matched uninjured cells, then average the scaled shifts across studies and phases for each cell type and outcome. We use cosine similarity to compare the zebrafish regeneration direction with the mouse regeneration and mouse scarring directions.

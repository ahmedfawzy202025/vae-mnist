# Variational Autoencoder (VAE) on MNIST — CNN Encoder/Decoder with KL Annealing

A convolutional VAE built from scratch in PyTorch, trained on MNIST, covering the full generative modeling loop: reconstruction, unconditional generation from the prior, and latent-space interpolation.

**Course project:** Generative Artificial Intelligence (ARTI5001), Master of AI & ML, University of Adelaide — Credit (71/100), 2026.

## Architecture

**Encoder:** two strided Conv2d layers (32, 64 channels) with BatchNorm, flattened to a dense layer, then two linear heads producing μ and log σ² for a 16-dimensional latent space.

**Decoder:** dense projection back to a feature map, then two ConvTranspose2d layers mirroring the encoder, reconstructing to 28×28.

**CNN over MLP, and why:** convolutions share weights across spatial positions and learn local features (edges, stroke ends) relevant to digit shape, and strided conv/transposed-conv form a symmetric downsampling/upsampling pipeline that matches the encoder-decoder structure the ELBO objective assumes.

**Latent dimension = 16:** tested against 8 (blurry, under-capacity) and 32 (unnecessary for MNIST's actual complexity) — 16 was the point where reconstructions were clean without the latent space having so much room that it stops being a compact, continuous representation.

**Loss: BCE, not MSE.** MNIST pixels cluster hard at 0 and 1 (they're closer to Bernoulli than Gaussian). MSE under-penalizes errors at those extremes — exactly where ink boundaries live — while BCE is the correct negative log-likelihood for binary-ish pixel data.

**KL annealing:** β linearly increased from 0 to 1 over the first 10 epochs. Without this, the KL term dominates early training and causes posterior collapse (the encoder gives up and just matches the prior, ignoring the input). Reconstruction-first, then gradually regularized, is what keeps the latent space both accurate and well-structured.

## Training

30 epochs, Adam (lr=1e-3), gradient clipping at 5.0, batch size 128.

![Training curves](results/training_curves.png)

Total and reconstruction loss decrease monotonically with no oscillation. KL loss decreases through the annealing window (epochs 1-10) as the encoder is progressively pressured toward the prior, then stabilizes — the visible bend at epoch 10 is the annealing schedule doing exactly what it's supposed to, and the flat KL afterward confirms no further posterior collapse.

Final losses: total 95.58, reconstruction 71.92, KL 23.65.

## Results

**Reconstructions** — test digits vs. their VAE reconstructions:

![Reconstructions](results/reconstructions.png)

Simpler digits (1, 7, 0) reconstruct more cleanly than visually complex ones (8, 5) — unsurprising, since more complex digits need to encode more information into the same 16-dimensional bottleneck.

**Unconditional generation** — 64 samples decoded from `z ~ N(0, I)`:

![Random generation](results/random_generation_8x8.png)

Most samples are recognizable handwritten-style digits, which is the actual evidence that the latent space is continuous and well-regularized rather than a lookup-table autoencoder — sampling an arbitrary point in the prior still produces a plausible image. A minority are ambiguous (e.g. between 4 and 9), consistent with the smooth interpolation property described below.

**Latent interpolation** — 12-step linear walk between two encoded test images:

![Latent interpolation](results/latent_interpolation.png)

No sharp discontinuities — smooth morphological transition through intermediate, plausible digit shapes. This is the clearest evidence that the model learned a semantically continuous manifold rather than memorized discrete points.

## Limitations (assessed honestly, not glossed over)

**Blur is a modeling limitation, not a training bug.** BCE-trained VAEs with a Gaussian/Bernoulli ELBO structurally average over uncertainty — this is inherent to the objective, not something more epochs would fix.

**No disentanglement.** Digit type, stroke thickness, slant, and size are mixed across latent dimensions rather than separated — varying one latent variable moves several visual properties at once, which limits interpretability of the latent space.

**Prior mismatch.** The isotropic N(0, I) prior assumes all 16 latent dimensions carry equal information; in practice, most of the useful signal likely concentrates in a subset of dimensions, meaning part of the latent capacity goes underused.

## What I'd try next

β-VAE with β > 1 (2-4) for better disentanglement, at some reconstruction-quality cost (Higgins et al., 2017); VQ-VAE / discrete latents to reduce blur by separating class from style information; a perceptual loss instead of pure BCE to push toward structure-based rather than pixel-based error; and extending the latent dimension with t-SNE/UMAP visualization to check whether digit classes actually form distinct clusters.

## Repo structure

```
notebooks/vae_mnist.ipynb   # full pipeline: data -> encoder/decoder -> VAE loss -> training -> generation -> interpolation
results/                     # sample batch, reconstructions, generation grid, interpolation, training curves
docs/assignment_brief.pdf    # assignment specification
requirements.txt
```

## Stack

Python, PyTorch, torchvision, matplotlib, NumPy.

## References

Kingma, D.P. and Welling, M. (2013) 'Auto-encoding variational Bayes', arXiv:1312.6114.
Higgins, I. et al. (2017) β-VAE: learning basic visual concepts with a constrained variational framework.

## Author

Ahmed Fawzy — Senior VAS Engineer, Applogic Networks · Master of AI & ML, University of Adelaide (2026) · 20+ years in network traffic analysis, now applying that background to applied machine learning.

# Method notes

## Field representation

A sample is `(K, N, sigma, blur)`:

- `K ∈ [0,1]^{32×32}` — low-frequency transmittance (haze, thin cloud, shadow).
- `N ∈ R^{32×32×3}` — additive airlight/glare.
- `sigma ∈ [0, 0.12]` — per-image noise scale (realisation redrawn every time).
- `blur = (sigma_x, sigma_y, theta)` — anisotropic Gaussian, 11×11 kernel.

## Prior (no family names, no severity labels)

| Branch | Probability | Content |
|---|---|---|
| identity | 0.12 | K=1, N=0, sigma=0 (redrawn when building the bank) |
| transmission | 0.70 | level ~ U(0.15,1), structure = 2–4 octave value noise, `K = 1-(1-level)*S`, ambient ~ U(0.6,1)^3, `N += (1-K)*ambient` |
| glare | 0.50 | centre uniform, width ~ U(2,10) grid px, amplitude ~ U(0,1), tint ~ U(0.8,1)^3, `N += amp*G*tint` |
| noise | 0.50 | sigma ~ U(0,0.12) |
| blur | 0.50 | half isotropic ~ U(0.45,2.4); half anisotropic (1.2–3.2, 0.35–0.9, 0–pi) |

Frozen bank: 1,440 draws, seed 17, 32×32, identity redrawn. Measured statistics: K mean 0.841 / std 0.149; N mean 0.169 / std 0.165; sigma mean 0.033; 48.3% identity blur.

## Rendering

Per stage, per sample:

1. `y = clamp(conv_G(y))` with an 11×11 Gaussian, replicate padding, per-channel groups;
2. `y = clamp(K ⊙ y + N)`, with K/N bilinearly upsampled 32→224;
3. `y = clamp(y + eps)`, `eps ~ N(0, sigma^2)`.

Two stages draw independent indices from the bank.

## Ablation definitions

| Arm | K | N |
|---|---|---|
| Clean | degradation branch disabled | — |
| BlurNoise | 1 | 0 |
| K-only | original | 0 |
| N-only | 1 | original |
| Independent-K/N | original | bank index replaced by a frozen permutation |
| PRISM (two-stage) | original | original, same draw |

# PRISM

**Image-formation-guided spatial dual-field composition for robust fine-grained ship classification in optical remote sensing images.**

PRISM augments labelled source images with two independently drawn *continuous degradation fields* rendered in the sensor image plane:

```
x_deg = clamp( K2 ⊙ blur2( clamp( K1 ⊙ blur1(x) + N1 ) ) + N2 + noise )
```

`K` is a low-frequency transmittance field (haze, thin cloud, shadowing), `N` is an additive airlight/glare field, and each field also carries an anisotropic Gaussian kernel and a per-image noise scale. Fields are drawn from a frozen prior bank; **no degradation-family label, no target-domain image and no learned estimator** is used at training time.

## Results (3 seeds, macro-F1)

**FGSRCS, source-image-isolated evaluation split (7,739 crops, never used for model selection in this release)**

| Method | Clean | Weather (6) | Compound (4) |
|---|---|---|---|
| Clean baseline | 54.43 ± 1.71 | 41.75 ± 1.10 | 42.87 ± 1.10 |
| PRISM (two-stage) | **56.32 ± 1.51** | **46.27 ± 1.56** | **47.55 ± 1.62** |
| PRISM (one-stage) | 55.41 ± 1.67 | 45.22 ± 1.27 | 46.65 ± 1.03 |

**FGSC-23, Val 486 (selection + reporting split)**

| Method | Clean | Weather (6) | Compound (4) |
|---|---|---|---|
| Clean baseline | 76.29 ± 0.69 | 56.83 ± 0.72 | 60.20 ± 1.15 |
| PRISM (two-stage) | 75.79 ± 0.97 | **64.11 ± 0.44** | 66.16 ± 0.57 |
| PRISM (one-stage) | 77.02 ± 0.09 | 64.06 ± 0.83 | **67.03 ± 0.94** |

Stage count interacts with dataset and protocol: two stages win on FGSRCS, one stage wins on FGSC-23. There is **no established universal advantage** of a particular stage count.

## Repository layout

```
src/prism/           field prior, renderer, degradation protocols
scripts/             training / evaluation / ablation / figure generation
configs/             frozen protocol and strength-matching locks
tests/               renderer parity and inference smoke tests
docs/                method and protocol notes
```

## Quick start

```bash
PYTHONPATH=src python - <<'PY'
from PIL import Image
from prism import PRISMCompositor, sample_prior_fields

image = Image.new('RGB', (32, 32), (100, 140, 180))
aug = PRISMCompositor(bank=sample_prior_fields())
aug.degrade_pil(image, seed=17, probability=1.0).save('prism_demo.png')
PY
```

Training and evaluation entry points (single GPU, ResNet-50, 20 epochs):

```bash
python scripts/train_compare.py --dataset fgsrcs --arm prism  --seed 17 --epochs 20
python scripts/train_compare.py --dataset fgsrcs --arm prism1 --seed 17 --epochs 20   # one stage
python scripts/eval_sealed.py          # source-group-isolated evaluation
python scripts/eval_severity.py        # severity 1-5 curves (haze / cloud / glare)
python scripts/calibrate_strength.py   # Fit-only PSNR strength matching (no Val)
```

## Protocol notes

- The field bank is frozen: 1,440 draws, seed 17, 32×32 grid, identity branch redrawn; SHA-256 `4e8db74c…`.
- Rendering order per stage: Gaussian blur → clip → `K·y + N` → clip → additive noise → clip.
- Two stages share one operator implementation but draw **independent** field indices.
- `configs/protocol_lock.json` records every script hash, the split-file hash and the training protocol.
- `configs/strength_matching_lock.json` records the Fit-only PSNR quantile matching table (λ applied to K/N only; blur and noise untouched).

## Data and limitations

Datasets (FGSC-23, FGSRCS) are **not** redistributed; obtain them from their authors. Reported splits: FGSC-23 Fit 2,769 / Val 486 / Test 824; FGSRCS development Fit 2,585 / Val 863 and source-isolated evaluation 7,739 crops.

The evaluation split is source-image isolated but was previously used by earlier studies of this project, so it is **not a blind test**. The FGSRCS split isolates source images only; port, acquisition-time and vessel identity are not available, so independence at those levels is **not claimed**.

## Citation

```bibtex
@article{prism2026ship,
  title  = {Image-formation-guided spatial dual-field composition for robust fine-grained ship classification in optical remote sensing images},
  author = {PRISM authors},
  year   = {2026}
}
```

## License

Code: MIT. Datasets retain their original licenses.

## Tests

`tests/test_render.py` verifies that the renderer reproduces the frozen field-bank
reference bit for bit. It needs the frozen bank (`t0_bank.npz`, SHA-256 `4e8db74c…`),
which is **not** redistributed; place it at `runs_fgsc23_ncf/fields/t0_bank.npz`.

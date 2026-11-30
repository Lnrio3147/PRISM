# Result notes (frozen artefacts)

All numbers are macro-F1 over 23 (FGSC-23) / 17 (FGSRCS) classes, mean ± sample SD over seeds 17/29/43.

## FGSC-23, Val 486

| arm | Clean | Weather | Compound |
|---|---|---|---|
| clean | 76.29 ± 0.69 | 56.83 ± 0.72 | 60.20 ± 1.15 |
| BlurNoise | 76.41 ± 1.25 | 60.45 ± 1.66 | 63.69 ± 0.32 |
| K-only | 75.82 ± 1.18 | 61.08 ± 1.76 | 63.34 ± 0.65 |
| N-only | 76.27 ± 0.74 | 63.48 ± 0.83 | 66.12 ± 0.48 |
| Independent-K/N | 75.67 ± 0.13 | 63.67 ± 1.15 | 66.09 ± 0.98 |
| PRISM (two-stage) | 75.79 ± 0.97 | 64.11 ± 0.44 | 66.16 ± 0.57 |

Reading: removing the coupling costs little; removing N costs ~3 pp; N-only and Independent-K/N are close to the full method. Native ablations change perturbation strength as well as semantics, so these differences cannot be read as strict component contributions.

## FGSRCS, source-isolated evaluation (7,739 crops)

| arm | Clean | Weather | Compound |
|---|---|---|---|
| clean | 54.43 ± 1.71 | 41.75 ± 1.10 | 42.87 ± 1.10 |
| PRISM (two-stage) | 56.32 ± 1.51 | 46.27 ± 1.56 | 47.55 ± 1.62 |
| PRISM (one-stage) | 55.41 ± 1.67 | 45.22 ± 1.27 | 46.65 ± 1.03 |

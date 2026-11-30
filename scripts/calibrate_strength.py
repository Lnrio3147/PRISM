# -*- coding: utf-8 -*-
"""Experiment A-2: Fit-only strength matching (PSNR distribution) for K/N arms.

Calibrates a monotone lambda lookup on the Fit split only, saves the locked table,
and reports matched/unmatched statistics. No Val/Test is read for calibration.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
A2 = OUT / 'A2_matching'
A2.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(M / 'src'), str(M / 'outputs/sdfc_external_20261122'),
                str(M / 'outputs/sdfc_spatial_ablation_20261123')]
import run_external as base  # noqa: E402
from maritime_robust.t0_field import load_bank, BANK_SHA256, DEFAULT_BANK  # noqa: E402
from maritime_robust.cifar_field_estimator import gaussian_kernels  # noqa: E402

LAMBDAS = [round(0.2 + 0.1 * i, 2) for i in range(29)]   # 0.2 .. 3.0
N_IMAGES = 300
SEL_SEED = 20261124


class Scaled:
    """K/N-variant renderer with a per-sample strength scale applied to K and N."""

    def __init__(self, mode, perm=None):
        bank = load_bank(DEFAULT_BANK, BANK_SHA256)
        self.k = torch.as_tensor(bank['K'], dtype=torch.float32)
        self.n = torch.as_tensor(bank['N'], dtype=torch.float32)
        self.sigma = torch.as_tensor(bank['sigma'], dtype=torch.float32)
        self.kernels = gaussian_kernels(torch.as_tensor(bank['blur'], dtype=torch.float32))
        self.mode, self.perm = mode, perm
        self.nf = int(self.k.shape[0])

    @torch.no_grad()
    def render(self, clean, generator, fields=2, lam=1.0):
        value = clean.clone(); b, c, h, w = value.shape
        for _ in range(fields):
            picks = torch.randint(self.nf, (b,), generator=generator)
            k = F.interpolate(self.k[picks], size=(h, w), mode='bilinear', align_corners=False)
            idx = picks if self.perm is None else self.perm[picks]
            n = F.interpolate(self.n[idx], size=(h, w), mode='bilinear', align_corners=False)
            if self.mode in ('blurnoise', 'nonly'):
                k = torch.ones_like(k)
            if self.mode in ('blurnoise', 'konly'):
                n = torch.zeros_like(n)
            if lam != 1.0:
                k = 1.0 + lam * (k - 1.0)
                n = lam * n
            kernels = self.kernels[picks].repeat_interleave(c, 0)
            padded = F.pad(value.reshape(1, b * c, h, w), (5, 5, 5, 5), mode='replicate')
            value = F.conv2d(padded, kernels, groups=b * c).reshape(b, c, h, w).clamp(0, 1)
            value = (k * value + n).clamp(0, 1)
            noise = torch.randn(value.shape, generator=generator)
            value = (value + noise * self.sigma[picks, None, None, None]).clamp(0, 1)
        return value


class Ref:
    def __init__(self):
        from maritime_robust.t0_field import T0FieldAugment
        self.op = T0FieldAugment(device='cpu', expect_sha256=BANK_SHA256)

    def render(self, x, g, fields=2, lam=1.0):
        return self.op.render(x, g, fields=fields)


def psnr(a, b):
    mse = float(F.mse_loss(a, b).item())
    return float('inf') if mse <= 0 else float(10 * np.log10(1.0 / mse))


def render_one(op, x, image_index, lam=1.0):
    g = torch.Generator().manual_seed(77000 + image_index)
    return op.render(x, g, fields=2, lam=lam)


def select_fit():
    rows = list(csv.DictReader(open(M / 'data/fgsc23/split_manifest.csv')))
    val = [r for r in rows if r['split'] == 'val']
    vh = {r['sha256'] for r in val}
    fit = [r for r in rows if r['split'] == 'fit' and r['sha256'] not in vh]
    fit.sort(key=lambda r: r['sha256'])
    idx = np.random.default_rng(SEL_SEED).choice(len(fit), N_IMAGES, replace=False)
    return [fit[i] for i in sorted(idx)]


def main():
    rows = select_fit()
    imgs = np.stack([base.load_image(r) for r in rows])
    x = base.tensor(imgs)
    ref = Ref()
    perm = torch.as_tensor(np.random.default_rng(SEL_SEED).permutation(
        int(load_bank(DEFAULT_BANK, BANK_SHA256)['K'].shape[0])))
    targets = np.array([psnr(render_one(ref, x[i:i + 1], i), x[i:i + 1]) for i in range(len(x))])
    ops = {'indepkn': Scaled('indepkn', perm), 'konly': Scaled('konly'), 'nonly': Scaled('nonly')}
    summary, tables = {}, {}
    for name, op in ops.items():
        base_psnr = np.array([psnr(render_one(op, x[i:i + 1], i, 1.0), x[i:i + 1]) for i in range(len(x))])
        grid = {}
        for lam in LAMBDAS:
            grid[lam] = np.array([psnr(render_one(op, x[i:i + 1], i, lam), x[i:i + 1]) for i in range(len(x))])
        # per-image lambda by monotone interpolation on the PSNR(lambda) curve
        lam_sel = np.empty(len(x))
        for i in range(len(x)):
            ys = np.array([grid[l][i] for l in LAMBDAS])
            order = np.argsort(ys)
            lam_sel[i] = np.interp(targets[i], ys[order], np.array(LAMBDAS)[order])
        lam_sel = np.clip(lam_sel, LAMBDAS[0], LAMBDAS[-1])
        matched = np.array([psnr(render_one(op, x[i:i + 1], i, float(lam_sel[i])), x[i:i + 1]) for i in range(len(x))])
        # lookup table lambda(psnr_at_lambda1) on 20 quantile bins
        qs = np.quantile(base_psnr, np.linspace(0, 1, 21))
        lut = []
        for a, b in zip(qs[:-1], qs[1:]):
            m = (base_psnr >= a) & (base_psnr <= b)
            lut.append([float(a), float(b), float(np.median(lam_sel[m])) if m.any() else 1.0])
        tables[name] = lut
        err = np.abs(matched - targets)
        summary[name] = dict(
            n=len(x), lambda_min=float(lam_sel.min()), lambda_median=float(np.median(lam_sel)),
            lambda_max=float(lam_sel.max()),
            unmatched_frac_gt_0p5dB=float((err > 0.5).mean()),
            unmatched_frac_gt_1p0dB=float((err > 1.0).mean()),
            psnr_unmatched_mean=float(base_psnr.mean()), psnr_unmatched_sd=float(base_psnr.std(ddof=1)),
            psnr_target_mean=float(targets.mean()), psnr_target_sd=float(targets.std(ddof=1)),
            psnr_matched_mean=float(matched.mean()), psnr_matched_sd=float(matched.std(ddof=1)),
            w1_matched_vs_target=float(np.mean(np.abs(np.sort(matched) - np.sort(targets)))),
            w1_unmatched_vs_target=float(np.mean(np.abs(np.sort(base_psnr) - np.sort(targets)))))
        np.savez_compressed(A2 / f'{name}_psnr.npz', target=targets, unmatched=base_psnr, matched=matched,
                            lam=lam_sel, lambdas=np.array(LAMBDAS),
                            grid=np.array([grid[l] for l in LAMBDAS]))
        print(name, summary[name], flush=True)
    lock = dict(selection_seed=SEL_SEED, n_images=len(x), reference='SDFC two-stage render (T0FieldAugment)',
                lambdas=LAMBDAS, lookup_lut=(lambda p: None),
                fit_only=True, note='lambda chosen by PSNR quantile matching on Fit; no Val used',
                lookup=tables, summary=summary)
    (A2 / 'matching_lock.json').write_text(json.dumps(lock, indent=2), encoding='utf-8')
    import hashlib
    print('LOCK_SHA', hashlib.sha256((A2 / 'matching_lock.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    main()

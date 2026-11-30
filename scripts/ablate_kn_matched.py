# -*- coding: utf-8 -*-
"""A-2 runner: strength-matched K/N arms on the locked protocol.

Wraps eaai_kn_runner (v1, used unchanged for experiment A) and adds matched arms:
  indepkn_m  Independent-KN with Fit-calibrated PSNR quantile matching vs SDFC
  nonly_m    N-only with the same matching
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
sys.path[:0] = [str(OUT / 'scripts'), str(M / 'src'), str(M / 'outputs/sdfc_external_20261122'),
                str(M / 'outputs/sdfc_spatial_ablation_20261123')]
import eaai_kn_runner as k1  # noqa: E402
from maritime_robust.t0_field import load_bank, BANK_SHA256, DEFAULT_BANK  # noqa: E402
from maritime_robust.cifar_field_estimator import gaussian_kernels  # noqa: E402

LOCK = json.load(open(OUT / 'A2_matching/matching_lock.json'))
MATCHED = {'indepkn_m': 'indepkn', 'nonly_m': 'nonly'}


class MatchedField(k1.KNField):
    """K/N variant whose per-sample strength is rescaled to match the SDFC PSNR distribution."""

    def __init__(self, mode, lut, perm=None):
        super().__init__(mode, perm)
        self.lut = np.array([[a, b, l] for a, b, l in lut], np.float64)

    def _lookup(self, psnr):
        lo = self.lut[:, 0]; hi = self.lut[:, 1]; lam = self.lut[:, 2]
        out = np.full(len(psnr), 1.0)
        for i, p in enumerate(psnr):
            m = (p >= lo) & (p <= hi)
            out[i] = lam[m][0] if m.any() else 1.0
        return out

    @staticmethod
    def _psnr(a, b):
        mse = F.mse_loss(a, b, reduction='none').mean(dim=(1, 2, 3))
        return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))

    @torch.no_grad()
    def render(self, clean, generator, fields):
        state = generator.get_state()
        z1 = super().render(clean, generator, fields)
        generator.set_state(state)
        p = self._psnr(z1, clean).cpu().numpy()
        lam = self._lookup(p)
        lam_t = torch.tensor(lam, dtype=torch.float32)[:, None, None, None]
        value = clean.clone()
        b, c, h, w = value.shape
        for _ in range(fields):
            picks = torch.randint(self.n_fields, (b,), generator=generator)
            k = F.interpolate(self.k[picks], size=(h, w), mode='bilinear', align_corners=False)
            idx = picks if self.perm is None else self.perm[picks]
            n = F.interpolate(self.n[idx], size=(h, w), mode='bilinear', align_corners=False)
            if self.mode in ('blurnoise', 'nonly'):
                k = torch.ones_like(k)
            if self.mode in ('blurnoise', 'konly'):
                n = torch.zeros_like(n)
            k = 1.0 + lam_t * (k - 1.0)
            n = lam_t * n
            kernels = self.kernels[picks].repeat_interleave(c, 0)
            padded = F.pad(value.reshape(1, b * c, h, w), (5, 5, 5, 5), mode='replicate')
            value = F.conv2d(padded, kernels, groups=b * c).reshape(b, c, h, w).clamp(0, 1)
            value = (k * value + n).clamp(0, 1)
            noise = torch.randn(value.shape, generator=generator)
            value = (value + noise * self.sigma[picks, None, None, None]).clamp(0, 1)
        return value


def factory(arm):
    if arm in MATCHED:
        key = MATCHED[arm]
        n = int(load_bank(DEFAULT_BANK, BANK_SHA256)['K'].shape[0])
        perm = torch.as_tensor(np.random.default_rng(k1.PERM_SEED).permutation(n))
        return MatchedField(key, LOCK['lookups'][key], perm if key == 'indepkn' else None)
    return k1.build_operator(arm)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=list(MATCHED), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--tag', default='a2match')
    a = p.parse_args()
    k1.build_operator = factory
    k1.RUNS = OUT / 'runs'
    k1.main(argparse.Namespace(arm=a.arm, seed=a.seed, epochs=a.epochs, tag=a.tag, smoke_data=False))

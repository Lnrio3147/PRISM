"""Contract and numerical tests for the SC-T0 prototype (CPU only)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from maritime_robust import sc_t0 as S  # noqa: E402
from maritime_robust import t0_field as T  # noqa: E402

BANK = T.DEFAULT_BANK
needs_bank = pytest.mark.skipif(not BANK.is_file(), reason="frozen T0 bank not present")


def _small_aug(**kwargs):
    return S.SCT0FieldAugment(bank=T.sample_prior_fields(seed=3, n_fields=4, grid=8),
                              **kwargs)


def _identity_bank(n=2):
    return {"K": np.ones((n, 1, 8, 8), np.float32),
            "N": np.zeros((n, 3, 8, 8), np.float32),
            "sigma": np.zeros(n, np.float32),
            "blur": np.zeros((n, 3), np.float32)}


def _synthetic(h=64, w=64, seed=0, batch=1):
    """Smooth background + strong edges + texture, with a spatially varying K."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    base = 0.35 + 0.25 * torch.sin(xx / 7.0) + 0.15 * torch.cos(yy / 9.0)
    x = (base.expand(batch, 3, h, w).clone()
         + 0.1 * torch.rand(batch, 3, h, w, generator=g)).clamp(0, 1)
    k = torch.nn.functional.interpolate(
        0.35 + 0.5 * torch.rand(batch, 1, 8, 8, generator=g),
        size=(h, w), mode="bilinear", align_corners=False)
    n0 = (1 - k) * 0.8
    return x, k, n0


def _residual(n, x, k):
    return (S._grad_x(n) + x * S._grad_x(k)) ** 2 + \
           (S._grad_y(n) + x * S._grad_y(k)) ** 2


# ---------------------------------------------------------------- unit math --
def test_identity_case_k1_n0_0_is_identity():
    x = torch.rand(2, 3, 16, 16)
    n, stats = S.solve_coupled_field(torch.zeros_like(x), torch.ones(2, 1, 16, 16), x)
    assert torch.allclose(n, torch.zeros_like(x), atol=1e-6)
    assert stats.accepted and stats.objective_final <= stats.objective_initial + 1e-12
    y = x * 1.0 + n
    assert torch.allclose(y, x, atol=1e-6)


def test_identity_render_reproduces_input():
    aug = S.SCT0FieldAugment(bank=_identity_bank())
    x = torch.rand(1, 3, 8, 8)
    for v in S.VARIANTS:
        y = aug.render(x, torch.Generator().manual_seed(1), fields=2, variant=v)
        assert torch.allclose(y, x, atol=1e-6), v


def test_objective_does_not_increase():
    x, k, n0 = _synthetic(seed=1)
    for lam in (0.5, 1.0, 5.0):
        n, stats = S.solve_coupled_field(n0, k, x, lam=lam, max_iter=150)
        j0 = S.field_objective(n0, n0, k, x, lam, S.structure_weight(x))
        j1 = S.field_objective(n, n0, k, x, lam, S.structure_weight(x))
        assert bool((j1 <= j0 * (1 + 1e-5) + 1e-12).all())
        assert stats.accepted
        assert stats.objective_final <= stats.objective_initial * (1 + 1e-5) + 1e-12


def test_edge_weighted_leakage_is_reduced():
    x, k, n0 = _synthetic(seed=2)
    n, _ = S.solve_coupled_field(n0, k, x, lam=5.0, max_iter=150)
    w = S.structure_weight(x)
    before = (w * _residual(n0, x, k))
    after = (w * _residual(n, x, k))
    edge = w > torch.quantile(w, 0.9)
    ratio_all = float(after.sum() / before.sum())
    ratio_edge = float(after[edge.expand_as(after)].mean() /
                       before[edge.expand_as(before)].mean())
    assert ratio_all < 0.9, ratio_all
    assert ratio_edge < 0.8, ratio_edge
    assert ratio_edge < ratio_all  # the design targets edges *more* than flat areas


# ------------------------------------------------------------------ output ---
def test_degrade_array_contract_and_finiteness():
    aug = _small_aug()
    image = np.random.default_rng(0).random((40, 56, 3), dtype=np.float32)
    for v in S.VARIANTS:
        out = aug.degrade_array(image, seed=5, probability=1.0, variant=v)
        assert out.shape == image.shape and out.dtype == np.float32
        assert np.isfinite(out).all()
        assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    np.testing.assert_array_equal(
        aug.degrade_array(image, seed=5, probability=0.0, variant="C"), image)


def test_seed_reproducibility_and_variant_difference():
    aug = _small_aug()
    image = np.random.default_rng(1).random((32, 32, 3), dtype=np.float32)
    for v in ("B", "C"):
        a = aug.degrade_array(image, seed=9, probability=1.0, variant=v)
        b = aug.degrade_array(image, seed=9, probability=1.0, variant=v)
        np.testing.assert_array_equal(a, b)
        c = aug.degrade_array(image, seed=10, probability=1.0, variant=v)
        assert not np.array_equal(a, c)


def test_invalid_variant_rejected():
    aug = _small_aug()
    with pytest.raises(ValueError):
        aug.degrade_array(np.zeros((8, 8, 3), np.float32), seed=1, variant="D")


# ----------------------------------------------------------- parity / scope --
@needs_bank
def test_variant_a_is_bit_identical_to_frozen_t0():
    bank = T.load_bank(BANK)
    t0 = T.T0FieldAugment(bank)
    sc = S.SCT0FieldAugment(bank)
    clean = torch.rand(2, 3, 64, 64)
    ref = t0.render(clean, torch.Generator().manual_seed(123), fields=2)
    got = sc.render(clean, torch.Generator().manual_seed(123), fields=2, variant="A")
    assert torch.equal(ref, got)
    image = np.random.default_rng(3).random((48, 48, 3), dtype=np.float32)
    np.testing.assert_array_equal(t0.degrade_array(image, seed=4, probability=1.0),
                                  sc.degrade_array(image, seed=4, probability=1.0,
                                                   variant="A"))


def test_public_transform_takes_no_labels():
    contract = S.transform_contract()
    forbidden = {"label", "labels", "target", "targets", "y", "split", "index"}
    for name, params in contract.items():
        assert not (forbidden & {p.lower() for p in params}), (name, params)
    assert "image" in contract["degrade_array"] and "seed" in contract["degrade_array"]


def test_render_stats_are_reported_and_cost_is_measured():
    aug = _small_aug(lam=2.0)
    x = torch.rand(1, 3, 224, 224)
    y, stats = aug.render(x, torch.Generator().manual_seed(2), fields=1,
                          variant="C", return_stats=True)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert len(stats) == 1
    s = stats[0]
    assert s.iterations > 0 and np.isfinite(s.seconds) and s.seconds >= 0
    assert 0.0 <= s.negative_fraction <= 1.0

    timings = {}
    for v in ("A", "C"):
        t0 = time.perf_counter()
        for _ in range(3):
            aug.render(x, torch.Generator().manual_seed(5), fields=1, variant=v)
        timings[v] = (time.perf_counter() - t0) / 3
    print(f"\nCPU 224x224, 1 field: A={timings['A']*1e3:.1f} ms, "
          f"C={timings['C']*1e3:.1f} ms")
    assert timings["C"] < 2.0

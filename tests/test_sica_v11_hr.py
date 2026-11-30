"""The 224x224 SICA adapter must reproduce the frozen 32x32 generator exactly.

docs/FGSC23_SICA_PREREG.md §1: only pixel-unit scales may change.  These tests
pin the numerical equivalence at px_scale=1, the RNG stream, the pool alignment
and the bank adaptation rule.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "src"))

from maritime_robust import sica_v11 as V  # noqa: E402
from maritime_robust import sica_v11_hr as HR  # noqa: E402

BANK = PROJECT / "artifacts/cifar_ablation/matched_random.npz"


@pytest.fixture(scope="module")
def bank32():
    return V.load_bank(BANK)


@pytest.fixture(scope="module")
def images():
    rng = np.random.default_rng(0)
    return [rng.random((32, 32, 3)).astype(np.float32) for _ in range(2)]


def _recipes(bank):
    rng = np.random.default_rng(1)
    out = V.draw_pool(6, bank, rng, 1.0, struct_p=0.75)
    out.append(V.Recipe(3, 9, 2, "lfreq", 1.0, n_fields=2))
    out.append(V.Recipe(3, 9, 2, "displace", 1.0, n_fields=2))
    out.append(V.Recipe(3, 9, 2, "resample", 1.0, n_fields=2))
    out.append(V.Recipe(3, 9, 2, "gain", 1.0, n_fields=2))
    out.append(V.Recipe(3, 9, 2, "offset", 1.0, n_fields=2))
    return out


def test_field_draw_matches_frozen(bank32, images):
    for k, rec in enumerate(_recipes(bank32)):
        for img in images:
            a = V.apply_field_draw(img, bank32, rec, np.random.default_rng(100 + k))
            b = HR.apply_field_draw(img, bank32, rec, np.random.default_rng(100 + k),
                                    kernel_size=11)
            assert np.allclose(a, b, atol=1e-5), (k, rec.describe())


def test_recipe_matches_frozen(bank32, images):
    for k, rec in enumerate(_recipes(bank32)):
        for img in images:
            a = V.apply_recipe(img, bank32, rec, np.random.default_rng(200 + k))
            b = HR.apply_recipe(img, bank32, rec, np.random.default_rng(200 + k),
                                px_scale=1.0, kernel_size=11)
            assert np.allclose(a, b, atol=1e-5), (k, rec.describe())


def test_pool_entry_matches_frozen(bank32, images):
    rec = _recipes(bank32)[0]
    a = V.apply_pool_entry(images[0], bank32, rec, 17, 3, 42)
    b = HR.apply_pool_entry(images[0], bank32, rec, 17, 3, 42,
                            px_scale=1.0, kernel_size=11)
    assert np.allclose(a, b, atol=1e-5)
    c = HR.apply_pool_entry(images[0], bank32, rec, 17, 3, 42,
                            px_scale=1.0, kernel_size=11)
    assert np.array_equal(b, c), "per-sample draw is not deterministic"


def test_bank_scaling_rule(bank32):
    hr = HR.adapt_bank(bank32, size=224, px_scale=7.0)
    assert hr["ku"].shape == (len(bank32["sigma"]), 224, 224)
    assert hr["nu"].shape == (len(bank32["sigma"]), 224, 224, 3)
    assert np.allclose(hr["blur"][:, :2], bank32["blur"][:, :2] * 7.0)
    assert np.array_equal(hr["blur"][:, 2], bank32["blur"][:, 2])
    assert np.array_equal(hr["sigma"], bank32["sigma"]), "pixel noise must not scale"


def test_aligned_pool_shares_fields():
    a1 = HR.draw_pool_aligned(64, 50, field_seed=7, struct_seed=8,
                              g=1.0, struct_p=0.0)
    sica = HR.draw_pool_aligned(64, 50, field_seed=7, struct_seed=8,
                                g=1.0, struct_p=0.75)
    assert all(r.struct == "none" for r in a1)
    assert sum(r.struct != "none" for r in sica) > 40
    assert [(r.i, r.j) for r in a1] == [(r.i, r.j) for r in sica]
    assert all(r.i != r.j for r in sica)


def test_aligned_pool_is_a_pool_draw():
    """Same distribution as draw_pool: distinct fields, U(0.15,1) * g strength."""
    pool = HR.draw_pool_aligned(256, 100, field_seed=1, struct_seed=2,
                                g=0.5, struct_p=0.75)
    st = [r.strength for r in pool if r.struct != "none"]
    assert 0.15 * 0.5 - 1e-6 <= min(st) and max(st) <= 0.5 + 1e-6

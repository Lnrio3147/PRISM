"""Contract tests for the frozen PRISM field augmentation (delivery phase)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "scripts"))

from prism import render as T  # noqa: E402

BANK = T.DEFAULT_FIELD_BANK
needs_bank = pytest.mark.skipif(not BANK.is_file(), reason="frozen PRISM bank not present")


# ------------------------------------------------------------------- prior --
@needs_bank
def test_generated_bank_matches_frozen_arrays():
    frozen = T.load_bank(BANK)
    generated = T.sample_prior_fields()
    assert generated["K"].shape == frozen["K"].shape
    for key in ("K", "N", "sigma", "blur"):
        np.testing.assert_array_equal(generated[key], frozen[key])


def test_prior_is_deterministic_and_configurable():
    a = T.sample_prior_fields(seed=5, n_fields=12, grid=16)
    b = T.sample_prior_fields(seed=5, n_fields=12, grid=16)
    c = T.sample_prior_fields(seed=6, n_fields=12, grid=16)
    for key in ("K", "N", "sigma", "blur"):
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["K"], c["K"])
    assert a["K"].shape == (12, 1, 16, 16)
    assert a["N"].shape == (12, 3, 16, 16)


def test_identity_branch_is_redrawn():
    bank = T.sample_prior_fields(seed=17, n_fields=40, grid=8)
    assert not any(T.is_identity(k, n, s) for k, n, s in
                   zip(bank["K"], bank["N"], bank["sigma"]))
    raw = T.sample_prior_fields(seed=17, n_fields=40, grid=8, redraw_identity=False)
    assert raw["K"].shape == bank["K"].shape


def test_bank_checksum_is_content_based(tmp_path):
    bank = T.sample_prior_fields(seed=3, n_fields=4, grid=8)
    path = tmp_path / "bank.npz"
    T.save_bank(bank, path)
    loaded = T.load_bank(path)
    assert T.bank_checksum(bank) == T.bank_checksum(loaded)
    with pytest.raises(ValueError):
        T.load_bank(path, expect_sha256="0" * 64)
    with pytest.raises(FileNotFoundError):
        T.load_bank(tmp_path / "missing.npz")


# ---------------------------------------------------------------- renderer --
@needs_bank
def test_render_matches_frozen_fieldbank_reference():
    import maritime_main as mm

    bank = T.load_bank(BANK)
    aug = T.PRISMCompositor(bank)
    reference = mm.FieldBank(BANK, device="cpu")
    rng = np.random.default_rng(0)
    clean = torch.from_numpy(rng.random((3, 3, 64, 64), dtype=np.float32))
    ours = aug.render(clean, torch.Generator().manual_seed(123), fields=2)
    theirs = reference.apply(clean, torch.Generator().manual_seed(123),
                             repeats=1, fields=2)
    assert torch.equal(ours, theirs)


@needs_bank
def test_degrade_is_deterministic_in_range_and_respects_probability():
    aug = T.PRISMCompositor(bank_path=BANK)
    image = np.random.default_rng(1).random((48, 64, 3), dtype=np.float32)
    a = aug.degrade_array(image, seed=7, probability=1.0)
    b = aug.degrade_array(image, seed=7, probability=1.0)
    c = aug.degrade_array(image, seed=8, probability=1.0)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == image.shape and a.dtype == np.float32
    assert 0.0 <= float(a.min()) and float(a.max()) <= 1.0
    np.testing.assert_array_equal(aug.degrade_array(image, seed=7, probability=0.0), image)


@needs_bank
def test_degrade_pil_roundtrip():
    from PIL import Image
    aug = T.PRISMCompositor(bank_path=BANK)
    image = Image.fromarray(np.random.default_rng(2).integers(
        0, 256, (32, 32, 3), dtype=np.uint8))
    out = aug.degrade_pil(image, seed=11, probability=1.0)
    assert out.mode == "RGB" and out.size == image.size
    assert not np.array_equal(np.asarray(out), np.asarray(image))


def test_invalid_probability_rejected():
    aug = T.PRISMCompositor(bank=T.sample_prior_fields(seed=1, n_fields=3, grid=8))
    with pytest.raises(ValueError):
        aug.degrade_array(np.zeros((8, 8, 3), np.float32), seed=1, probability=1.5)

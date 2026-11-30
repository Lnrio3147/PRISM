"""Contracts for the NCF diagnostics: oracle fitter, field-count control, bank paths."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import maritime_diag as diag  # noqa: E402


def image(seed=0, size=32):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, size, size, generator=g)


def psnr(a, b):
    return float(-10 * (a - b).square().mean().clamp_min(1e-10).log10())


def test_near_zero_blur_is_identity():
    x = image()
    raw = torch.full((1, 3), -6.0)
    with torch.no_grad():
        out = diag.differentiable_blur(x, raw)
    assert torch.allclose(out, x, atol=2e-3)


def test_oracle_fits_a_field_inside_its_own_class():
    """A constant (K, N) is exactly representable, so the oracle must find it."""
    clean = image(size=64)
    k = torch.full((1, 1, 8, 8), 0.6)
    n = torch.full((1, 3, 8, 8), 0.25)
    import torch.nn.functional as F
    target = (F.interpolate(k, size=(64, 64), mode="bilinear", align_corners=False) * clean
              + F.interpolate(n, size=(64, 64), mode="bilinear", align_corners=False)).clamp(0, 1)
    with torch.no_grad():
        identity = psnr(clean, target)
    fitted_k, fitted_n, fitted_b = diag.fit_oracle(clean, target, steps=120, lr=0.05)
    with torch.no_grad():
        pred = (F.interpolate(fitted_k, size=(64, 64), mode="bilinear", align_corners=False)
                * diag.apply_blur_torch(clean, fitted_b)
                + F.interpolate(fitted_n, size=(64, 64), mode="bilinear", align_corners=False)).clamp(0, 1)
        fit = psnr(pred, target)
    assert fit > identity + 8


def test_field_count_changes_the_applied_bank(tmp_path):
    rng = np.random.default_rng(0)
    k = np.stack([rng.uniform(.5, 1, (1, 8, 8)).astype(np.float32) for _ in range(4)])
    n = np.stack([rng.uniform(-.1, .1, (3, 8, 8)).astype(np.float32) for _ in range(4)])
    np.savez_compressed(tmp_path / "bank.npz", K=k, N=n,
                        sigma=np.zeros(4, np.float32), blur=np.full((4, 3), 0.0, np.float32))
    bank = diag.mm.FieldBank(tmp_path / "bank.npz", device="cpu")
    x = image(size=32)
    one = bank.apply(x, torch.Generator().manual_seed(0), 1, fields=1)
    two = bank.apply(x, torch.Generator().manual_seed(0), 1, fields=2)
    assert one.shape == two.shape
    assert not torch.allclose(one, two)


def test_resolve_banks_follows_the_run_output():
    config = {"output": "runs_main/maritime_diag_smoke",
              "banks": {"ncf": {"bank": "x", "calibration": "y"},
                        "ncf_single": {"bank": "x", "calibration": "y", "fields": 1},
                        "ncf_oracle": {"bank": "x", "calibration": "y", "fields": 2},
                        "ncf_random": {"bank": "x", "calibration": "y", "fields": 2}}}
    resolved = diag.resolve_banks(config)
    assert resolved["banks"]["ncf"]["bank"] == "x"          # frozen v2 bank untouched
    assert resolved["banks"]["ncf_oracle"]["bank"].startswith("runs_main/maritime_diag_smoke/")
    assert resolved["banks"]["ncf_single"]["calibration"].startswith("runs_main/maritime_diag_smoke/")


def test_render_namespace_is_the_frozen_v2_one():
    assert diag.render_config({"version": "maritime_diag"})["version"] == "maritime_main_v2"


def test_transfer_probe_pins_one_operator_across_images():
    """D3 is only a content test if both images get the same cloud centre.

    ``apply_components`` derives its seed from ``sample_id``, so using it for
    the partner image would silently test placement mismatch instead.
    """
    from PIL import Image
    from maritime_robust.degradations import corrupt
    a = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = Image.fromarray(np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    _, pa = corrupt(a, "cloud", 3, 12345)
    _, pb = corrupt(b, "cloud", 3, 12345)
    assert pa["cloud_center"] == pb["cloud_center"]
    _, pc = corrupt(b, "cloud", 3, 12346)
    assert pa["cloud_center"] != pc["cloud_center"]

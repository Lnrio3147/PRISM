"""Structural self-checks for DCSF (docs/FGSC23_BACKBONE_PREREG.md §2.5)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maritime_robust.backbone_dcsf import DCSF, GRID, SCALE_INDICES, WIDTH  # noqa: E402

torch.manual_seed(0)


def model(arm):
    import torchvision.models as tvm
    net = tvm.convnext_tiny(weights=None)
    net.classifier[2] = torch.nn.Linear(net.classifier[2].in_features, 23)
    return DCSF(net, arm=arm, n_classes=23)


@pytest.fixture(scope="module")
def batch():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 224, 224)
    xc = torch.randn(2, 3, 224, 224)
    return x, xc


@pytest.mark.parametrize("arm", ["r1", "r2", "r3"])
def test_zero_init_matches_r0(arm):
    """A fresh fusion arm must reproduce r0 exactly: the residual is zero-init."""
    torch.manual_seed(0)
    ref = model("r0").eval()
    torch.manual_seed(2)
    m = model(arm).eval()
    m.backbone.load_state_dict(ref.backbone.state_dict())
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        a, b = ref(x), m(x)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_gate_is_a_simplex():
    torch.manual_seed(2)
    m = model("r2")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = m(x, return_aux=True)
    w = out["weights"]
    assert w.shape == (2, 3)
    assert torch.allclose(w.sum(-1), torch.ones(2), atol=1e-6)
    assert bool((w > 0).all())


def test_r1_weights_are_static():
    torch.manual_seed(2)
    m = model("r1")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        w1 = m(x, return_aux=True)["weights"]
        w2 = m(x * 0.3 + 1.0, return_aux=True)["weights"]
    assert torch.allclose(w1, torch.full_like(w1, 1 / 3))
    assert torch.allclose(w1, w2)


def test_inference_needs_only_one_image():
    torch.manual_seed(2)
    for arm in ("r2", "r3"):
        m = model(arm)
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            out = m(x)                       # no clean view, no label
        assert out.shape == (2, 23)


def test_reliability_is_computed_on_clean_pairs(batch):
    x, xc = batch
    torch.manual_seed(2)
    m = model("r3")
    applied = torch.tensor([True, False])
    out = m(x, x_clean=xc, applied=applied, return_aux=True)
    assert out["kl"] is not None and torch.isfinite(out["kl"])
    assert float(out["kl"]) >= 0.0


def test_reliability_skips_when_nothing_degraded(batch):
    x, xc = batch
    torch.manual_seed(2)
    m = model("r3")
    out = m(x, x_clean=xc, applied=torch.tensor([False, False]), return_aux=True)
    assert out["kl"] is None


def test_reliability_pair_target_is_sharp(batch):
    """Identical views give d = 0 and a uniform q, so KL(q||g) == log 3 - H(g)."""
    x, _ = batch
    torch.manual_seed(2)
    m = model("r3")
    out = m(x, x_clean=x.clone(), applied=torch.tensor([True, True]), return_aux=True)
    g = out["weights"]
    # KL(uniform || g) = -log 3 - mean_s log g_s
    expected = -torch.log(torch.tensor(3.0)) - torch.log(g + 1e-8).mean(-1).mean()
    assert torch.allclose(out["kl"], expected, atol=1e-5)


def test_clean_branch_gets_no_gradient(batch):
    x, xc = batch
    torch.manual_seed(2)
    m = model("r3")
    xc = xc.clone().requires_grad_(True)
    out = m(x, x_clean=xc, applied=torch.tensor([True, True]), return_aux=True)
    out["kl"].backward()
    assert xc.grad is None
    assert any(p.grad is not None for p in m.gate.parameters())


def test_scales_and_shapes():
    torch.manual_seed(2)
    m = model("r2")
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        feats = m.stages(x)
        zs = m.project(feats)
    assert [tuple(f.shape[1:]) for f in feats] == [(192, 28, 28), (384, 14, 14), (768, 7, 7)]
    assert all(tuple(z.shape[1:]) == (WIDTH, GRID, GRID) for z in zs)
    assert len(SCALE_INDICES) == len(zs) == 3


def test_parameter_counts_grow_only_by_the_branch():
    base, full = model("r3").parameter_counts()
    assert base > 0 and full > base
    assert (full - base) < 0.09 * full

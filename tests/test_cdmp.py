"""Unit checks for the CDMP losses (docs/FGSC23_CDMP_PREREG.md §2.2-2.3)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maritime_robust import cdmp as C  # noqa: E402

torch.manual_seed(0)


def test_jsd_zero_for_identical_predictions():
    x = torch.randn(4, 23)
    assert float(C.jsd(x, x)) < 1e-7


def test_jsd_is_symmetric_and_non_negative():
    a, b = torch.randn(3, 23), torch.randn(3, 23) * 2
    f, r = float(C.jsd(a, b)), float(C.jsd(b, a))
    assert abs(f - r) < 1e-6 and f >= 0.0


def test_teacher_targets_drop_true_class_and_gate_low_confidence():
    logits = np.zeros((1, 5), np.float32)
    logits[0, [2, 1, 3, 0]] = [5.0, 2.0, 1.0, 0.5]     # p_2 ~ 0.93, p_0 ~ 0.005
    gate, comp, margin = C.teacher_targets(logits, np.array([0]))
    assert not gate[0]                                   # teacher predicts 2, not 0
    assert 0 not in comp[0]
    assert set(comp[0].tolist()) == {2, 1, 3}            # top-k among non-true
    gate2, _, _ = C.teacher_targets(logits, np.array([2]))
    assert bool(gate2[0])


def test_teacher_margins_are_probability_units():
    logits = np.array([[10.0, 0.0, 0.0, 0.0, 0.0]], np.float32)
    _, comp, margin = C.teacher_targets(logits, np.array([0]))
    assert margin.min() >= 0.0 and margin.max() <= 1.0
    p0 = np.exp(10.0) / (np.exp(10.0) + 4.0)
    p1 = 1.0 / (np.exp(10.0) + 4.0)
    assert abs(float(margin[0, 0]) - (p0 - p1)) < 1e-5


def test_boundary_loss_zero_when_margins_already_met():
    y = torch.tensor([0, 1])
    comp = torch.tensor([[1, 2], [0, 2]])
    margin = torch.full((2, 2), 0.9)
    gate = torch.ones(2, dtype=torch.bool)
    good = torch.full((2, 23), -10.0)
    good[0, 0], good[1, 1] = 10.0, 10.0                  # each sample's own class
    logits = good                                        # prob margin ~1 >= rho*0.9
    assert float(C.boundary_loss(logits, logits, y, comp, margin, gate)) < 1e-6


def test_boundary_loss_is_bounded_by_the_cap():
    y = torch.tensor([0])
    comp = torch.tensor([[1, 2, 3]])
    margin = torch.ones(1, 3)
    gate = torch.ones(1, dtype=torch.bool)
    flat = torch.zeros(1, 23)                            # zero margins -> hinge = cap
    assert abs(float(C.boundary_loss(flat, flat, y, comp, margin, gate)) - C.CAP) < 1e-6


def test_boundary_loss_ignores_gated_and_nonpositive_competitors():
    y = torch.tensor([0])
    comp = torch.tensor([[1, 2, 3]])
    margin = torch.tensor([[0.8, -0.1, 0.5]])
    flat = torch.zeros(1, 23)
    h_all = float(C.boundary_loss(flat, flat, y, comp, margin,
                                  torch.ones(1, dtype=torch.bool)))
    h_off = float(C.boundary_loss(flat, flat, y, comp, margin,
                                  torch.zeros(1, dtype=torch.bool)))
    assert h_all > 0.0 and h_off == 0.0


def test_boundary_uses_the_worse_view():
    y = torch.tensor([0])
    comp = torch.tensor([[1, 2, 3]])
    margin = torch.full((1, 3), 1.0)
    gate = torch.ones(1, dtype=torch.bool)
    sharp = torch.zeros(1, 23)
    sharp[0, 0] = 10.0
    flat = torch.zeros(1, 23)
    both = float(C.boundary_loss(sharp, sharp, y, comp, margin, gate))
    mixed = float(C.boundary_loss(sharp, flat, y, comp, margin, gate))
    assert both < 1e-6 and mixed > 0.1


def test_gradients_reach_both_views():
    y = torch.tensor([0, 1])
    comp = torch.tensor([[1, 2], [0, 2]])
    margin = torch.full((2, 2), 0.9)
    gate = torch.ones(2, dtype=torch.bool)
    a = torch.zeros(2, 23, requires_grad=True)
    b = torch.zeros(2, 23, requires_grad=True)
    C.boundary_loss(a, b, y, comp, margin, gate).backward()
    assert a.grad is not None and b.grad is not None
    assert float(a.grad.abs().sum()) > 0 and float(b.grad.abs().sum()) > 0


def test_frozen_constants_match_the_preregistration():
    assert (C.K, C.THETA, C.RHO, C.CAP) == (3, 0.7, 0.5, 0.5)
    assert (C.LAM_JSD, C.LAM_CDMP) == (11.3, 0.31)

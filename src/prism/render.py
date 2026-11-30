"""PRISM: the frozen continuous random-field augmentation.

This is the method body used by the final FGSC-23 deliverable.  It is *not* a
new algorithm: the prior, the compositor and the bank construction are the
frozen ones from ``prism.fields`` / the internal training harness
and ``scripts/fgsc23_fields.py`` (stage ``prior``).  The module only exposes
them behind a stable, importable API.

Representation
--------------
A degradation is a continuous field ``x_deg = clamp(K * x + N)`` with a spatial
transmission ``K`` in [0, 1] and an additive airlight field ``N``, plus a
per-image Gaussian blur kernel and a global noise scale.  One augmentation step
composes two independently drawn fields (``fields_composed = 2``); the field
bank is a frozen set of 1440 draws from that prior.

Frozen configuration (``runs_fgsc23_ncf/fields/t0_bank.npz``)::

    grid = 32, seed = 17, n_fields = 1440, identity branch redrawn
    training: probability 0.5, two fields, one repeat each

Rendering parity
----------------
``PRISMCompositor.render`` reproduces ``scripts/maritime_main.FieldBank.apply``
bit for bit for the same bank, input tensor and ``torch.Generator``; the test
suite in ``tests/test_render.py`` asserts this against the frozen script.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .kernels import gaussian_kernels
from .fields import sample_degradation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIELD_BANK = PROJECT_ROOT / "runs_fgsc23_ncf/fields/t0_bank.npz"

PRIOR = {"grid": 32, "seed": 17, "n_fields": 1440,
         "families": 3, "severities": 5}
AUGMENT = {"probability": 0.5, "fields_composed": 2, "repeats": 1}
FIELD_BANK_SHA256 = "4e8db74cf42b2dab5098dd75fe4e514889980f18e98162f3308b6ee8b08ae4ec"
IMAGE_SIZE = 224


# ------------------------------------------------------------------ prior ---
def is_identity(k: np.ndarray, n: np.ndarray, sigma: float) -> bool:
    """The prior's 12% undegraded branch: K = 1, N = 0, sigma = 0."""
    return bool(np.all(k == 1) and np.all(n == 0) and sigma == 0)


def sample_prior_fields(seed: int = PRIOR["seed"], n_fields: int = PRIOR["n_fields"],
                        grid: int = PRIOR["grid"],
                        redraw_identity: bool = True) -> dict[str, np.ndarray]:
    """Draw the frozen PRISM bank from the continuous prior.

    Identical to ``scripts/fgsc23_fields.py: stage_prior``: one draw per field,
    the identity branch redrawn, ``lambda = 1`` (no strength matching).  The
    result is a pure function of ``(seed, n_fields, grid, redraw_identity)``.
    """
    rng = np.random.default_rng(seed)
    ks, ns, ss, bs = [], [], [], []
    while len(ks) < n_fields:
        k, n, s, b = sample_degradation(rng, grid, grid)
        if redraw_identity and is_identity(k, n, s):
            continue
        ks.append(k[None])
        ns.append(n.transpose(2, 0, 1))
        ss.append(float(s))
        bs.append(b)
    return {"K": np.stack(ks).astype(np.float32),
            "N": np.stack(ns).astype(np.float32),
            "sigma": np.asarray(ss, np.float32),
            "blur": np.stack(bs).astype(np.float32)}


def sha256_file(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_bank(bank: dict[str, np.ndarray], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **bank)
    return sha256_file(path)


def load_bank(path: str | Path = DEFAULT_FIELD_BANK,
              expect_sha256: str | None = None) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PRISM field bank missing: {path}")
    if expect_sha256 is not None:
        actual = sha256_file(path)
        if actual != expect_sha256:
            raise ValueError(f"PRISM field bank SHA-256 mismatch: expected "
                             f"{expect_sha256}, got {actual} ({path})")
    with np.load(path) as d:
        missing = {"K", "N", "sigma", "blur"} - set(d.files)
        if missing:
            raise ValueError(f"PRISM field bank {path} lacks {sorted(missing)}")
        bank = {k: d[k].astype(np.float32) for k in ("K", "N", "sigma", "blur")}
    if bank["K"].ndim != 4 or bank["N"].ndim != 4:
        raise ValueError("PRISM field bank arrays must be (F, 1, h, w) and (F, 3, h, w)")
    return bank


def bank_checksum(bank: dict[str, np.ndarray]) -> str:
    """Content checksum: stable across npz re-saves with different zip metadata."""
    import hashlib
    h = hashlib.sha256()
    for k in ("K", "N", "sigma", "blur"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(bank[k], np.float32).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------- renderer ---
class PRISMCompositor:
    """Frozen PRISM augmentation: sample two bank fields and compose them.

    ``render`` is the training-time operator; ``degrade_array`` / ``degrade_pil``
    are the deterministic single-image entry points (same seed -> same output).
    """

    def __init__(self, bank: dict[str, np.ndarray] | None = None,
                 bank_path: str | Path = DEFAULT_FIELD_BANK, device: str = "cpu",
                 expect_sha256: str | None = None):
        self.device = torch.device(device)
        self.bank = bank if bank is not None else load_bank(bank_path, expect_sha256)
        self.k = torch.as_tensor(self.bank["K"], dtype=torch.float32, device=self.device)
        self.n = torch.as_tensor(self.bank["N"], dtype=torch.float32, device=self.device)
        self.sigma = torch.as_tensor(self.bank["sigma"], dtype=torch.float32,
                                     device=self.device)
        self.kernels = gaussian_kernels(
            torch.as_tensor(self.bank["blur"], dtype=torch.float32, device=self.device))
        self.n_fields = int(self.k.shape[0])

    @torch.no_grad()
    def render(self, clean: torch.Tensor, generator: torch.Generator,
               fields: int = AUGMENT["fields_composed"],
               repeats: int = AUGMENT["repeats"]) -> torch.Tensor:
        """Compose ``fields`` bank draws onto ``clean`` (B, C, H, W) in [0, 1].

        Mirrors ``scripts/maritime_main.FieldBank.apply`` exactly: bilinear
        upsample of K and N, an 11x11 Gaussian kernel per draw (replicate
        padding), ``clamp(K * blur(y) + N)``, then fresh noise of scale sigma.
        """
        value = clean.clone()
        b, c, h, w = value.shape
        for _ in range(fields):
            picks = torch.randint(len(self.k), (b,), device=value.device,
                                  generator=generator)
            k = F.interpolate(self.k[picks], size=(h, w), mode="bilinear",
                              align_corners=False)
            n = F.interpolate(self.n[picks], size=(h, w), mode="bilinear",
                              align_corners=False)
            kernels = self.kernels[picks].repeat_interleave(c, 0)
            for _ in range(repeats):
                padded = F.pad(value.reshape(1, b * c, h, w), (5, 5, 5, 5),
                               mode="replicate")
                value = F.conv2d(padded, kernels, groups=b * c).reshape(b, c, h, w).clamp(0, 1)
                value = (k * value + n).clamp(0, 1)
            noise = torch.randn(value.shape, device=value.device, generator=generator)
            value = (value + noise * self.sigma[picks, None, None, None]).clamp(0, 1)
        return value

    def seed_generator(self, seed: int) -> torch.Generator:
        g = torch.Generator(device=self.device)
        g.manual_seed(int(seed))
        return g

    def degrade_array(self, image: np.ndarray, seed: int,
                      probability: float | None = AUGMENT["probability"],
                      fields: int = AUGMENT["fields_composed"],
                      repeats: int = AUGMENT["repeats"]) -> np.ndarray:
        """Degrade an HxWx3 float image in [0, 1]; deterministic given ``seed``."""
        arr = np.asarray(image, np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 image, got {arr.shape}")
        p = AUGMENT["probability"] if probability is None else float(probability)
        if probability is not None and not 0.0 <= p <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if np.random.default_rng(seed).random() >= p:
            return arr.copy()
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)[None]
        out = self.render(x.to(self.device), self.seed_generator(seed),
                          fields=fields, repeats=repeats)
        return out[0].permute(1, 2, 0).cpu().numpy()

    def degrade_pil(self, image, seed: int, **kwargs):
        """Degrade a PIL image; returns PIL RGB at the input resolution."""
        from PIL import Image
        arr = np.asarray(image.convert("RGB"), np.float32) / 255.0
        out = self.degrade_array(arr, seed, **kwargs)
        return Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))


def build_default_bank(path: str | Path = DEFAULT_FIELD_BANK) -> str:
    """Regenerate the frozen PRISM bank and write it; returns its SHA-256."""
    return save_bank(sample_prior_fields(), path)


def load_default_augment(device: str = "cpu") -> PRISMCompositor:
    """Convenience entry point for the shipped bank."""
    return PRISMCompositor(bank_path=DEFAULT_FIELD_BANK, device=device)


__all__ = ["PRIOR", "AUGMENT", "FIELD_BANK_SHA256", "DEFAULT_FIELD_BANK", "IMAGE_SIZE",
           "sample_prior_fields", "load_bank", "save_bank", "bank_checksum",
           "sha256_file", "is_identity", "PRISMCompositor", "build_default_bank",
           "load_default_augment"]

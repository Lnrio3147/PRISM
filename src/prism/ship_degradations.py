"""Frozen synthetic-degradation protocol for FGSC-23 ship recognition.

33 conditions: clean, 8 single families x 2 severities (3, 5), and the 8 fixed
compound pairs x 2 severities.  The families and their per-severity constants come
from the Hendrycks CIFAR-C definitions, which were calibrated for 32x32 inputs.
Ship images are evaluated at a fixed 224x224, so every parameter expressed in
*pixels* (motion-blur length, defocus disk radius, glass-blur shuffle window and
Gaussian sigma) is multiplied by SCALE = 224 / 32; every parameter that is already
dimensionless (noise sigma, fog coefficient, brightness shift, JPEG quality,
pixelate factor) is carried over unchanged.  Fog's fractal field is still generated
at 32x32 and upsampled, so its spatial structure keeps the CIFAR-C look.

Everything is deterministic given an explicit numpy Generator.  The phase documents
(docs/FGSC23_PREREG.md) freeze this module: the constants, the pair list, the order
inside a pair (first listed family first), the input size, and the resize filter.

    from maritime_robust.ship_degradations import CONDITIONS, degrade
    y = degrade(image_float_224, "fog+gaussian_noise", severity=3, rng=rng)

Synthetic only: this protocol says nothing about real maritime weather.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

INPUT_SIZE = 224
SCALE = INPUT_SIZE / 32.0
SEVERITIES = (3, 5)
FAMILIES = ("fog", "gaussian_noise", "motion_blur", "brightness",
            "jpeg_compression", "pixelate", "glass_blur", "defocus_blur")
PAIRS = (("fog", "gaussian_noise"), ("fog", "motion_blur"),
         ("brightness", "gaussian_noise"), ("motion_blur", "jpeg_compression"),
         ("jpeg_compression", "pixelate"), ("glass_blur", "pixelate"),
         ("gaussian_noise", "jpeg_compression"), ("defocus_blur", "pixelate"))


def condition_names():
    """Canonical order: clean, singles, then pairs, each at severity 3 then 5."""
    out = ["clean"]
    for fam in FAMILIES:
        for sev in SEVERITIES:
            out.append(f"{fam}_{sev}")
    for a, b in PAIRS:
        for sev in SEVERITIES:
            out.append(f"{a}+{b}_{sev}")
    return out


CONDITIONS = tuple(condition_names())
assert len(CONDITIONS) == 33


# ---------------------------------------------------------------------------
# parameters (CIFAR-C constants; pixel units scaled by SCALE)
# ---------------------------------------------------------------------------
_SINGLE = {
    "gaussian_noise": lambda s: {"sigma": [0.04, 0.06, 0.08, 0.09, 0.10][s - 1]},
    "brightness": lambda s: {"delta": [0.05, 0.1, 0.15, 0.2, 0.3][s - 1]},
    "jpeg_compression": lambda s: {"quality": [80, 65, 58, 50, 40][s - 1]},
    "pixelate": lambda s: {"factor": [0.95, 0.9, 0.85, 0.75, 0.65][s - 1]},
    "fog": lambda s: {"coef": [(.2, 3), (.5, 3), (0.75, 2.5), (1, 2), (1.5, 1.75)][s - 1][0],
                      "decay": [(.2, 3), (.5, 3), (0.75, 2.5), (1, 2), (1.5, 1.75)][s - 1][1]},
    "motion_blur": lambda s: {"radius": [6, 6, 6, 8, 9][s - 1] * SCALE,
                              "sigma": [1, 1.5, 2, 2, 2.5][s - 1] * SCALE},
    # alias_blur is the anti-aliasing sigma of the point-spread-function *kernel*,
    # not a length in image space: scaling it with the image made severity 3 blur
    # more than severity 5 (measured PSNR 19.7 vs 23.7 dB), so it stays unscaled.
    # See docs/FGSC23_PREREG.md amendment A1.
    "defocus_blur": lambda s: {"radius": [0.3, 0.4, 0.5, 1, 1.5][s - 1] * SCALE,
                               "alias_blur": [0.4, 0.5, 0.6, 0.2, 0.1][s - 1]},
    "glass_blur": lambda s: {"sigma": [0.05, 0.25, 0.4, 0.25, 0.4][s - 1] * SCALE,
                             "max_delta": int(round([1, 1, 1, 1, 1][s - 1] * SCALE)),
                             "iters": [1, 1, 1, 2, 2][s - 1]},
}


def params(family: str, severity: int) -> dict:
    return _SINGLE[family](severity)


# ---------------------------------------------------------------------------
# operators (all take and return float32 HxWx3 in [0, 1])
# ---------------------------------------------------------------------------
def _plasma_fractal(mapsize: int, decay: float, rng) -> np.ndarray:
    """Diamond-square field (CIFAR-C `plasma_fractal`), drawn from `rng`."""
    assert mapsize & (mapsize - 1) == 0
    a = np.zeros((mapsize, mapsize), np.float64)
    step, wibble = mapsize, 100.0

    def mean(arr):
        return arr / 4 + wibble * rng.uniform(-wibble, wibble, arr.shape)

    while step >= 2:
        corners = a[0:mapsize:step, 0:mapsize:step]
        sq = corners + np.roll(corners, -1, axis=0)
        sq = sq + np.roll(sq, -1, axis=1)
        a[step // 2:mapsize:step, step // 2:mapsize:step] = mean(sq)
        dr = a[step // 2:mapsize:step, step // 2:mapsize:step]
        ul = a[0:mapsize:step, 0:mapsize:step]
        a[0:mapsize:step, step // 2:mapsize:step] = mean(
            (dr + np.roll(dr, 1, axis=0)) + (ul + np.roll(ul, -1, axis=1)))
        a[step // 2:mapsize:step, 0:mapsize:step] = mean(
            (dr + np.roll(dr, 1, axis=1)) + (ul + np.roll(ul, -1, axis=0)))
        step //= 2
        wibble /= decay
    a -= a.min()
    return a / a.max()


def _line_kernel(radius: float, sigma: float, angle_deg: float) -> np.ndarray:
    """Anti-aliased motion-blur line kernel of length 2*radius+1."""
    n = int(2 * radius) + 1
    k = np.zeros((n, n), np.float32)
    t = np.linspace(-radius, radius, max(2, int(2 * radius) + 1))
    a = np.deg2rad(angle_deg)
    xs = np.clip(np.round(radius + t * np.cos(a)).astype(int), 0, n - 1)
    ys = np.clip(np.round(radius + t * np.sin(a)).astype(int), 0, n - 1)
    k[ys, xs] = 1.0
    if sigma > 0:
        k = cv2.GaussianBlur(k, (0, 0), sigmaX=sigma)
    s = k.sum()
    return k / s if s > 0 else k


def _disk(radius: float, alias_blur: float) -> np.ndarray:
    r = int(np.ceil(radius))
    L = np.arange(-r, r + 1)
    X, Y = np.meshgrid(L, L)
    d = (X ** 2 + Y ** 2 <= radius ** 2).astype(np.float32)
    d /= max(d.sum(), 1.0)
    if alias_blur > 0:
        d = cv2.GaussianBlur(d, (0, 0), sigmaX=max(float(alias_blur), 0.1))
    return d


def fog(x, p, rng):
    field = _plasma_fractal(32, p["decay"], rng)
    field = cv2.resize(field.astype(np.float32), (x.shape[1], x.shape[0]),
                       interpolation=cv2.INTER_LINEAR)[..., None]
    max_val = float(x.max())
    y = x + p["coef"] * field
    return np.clip(y * max_val / (max_val + p["coef"]), 0, 1)


def gaussian_noise(x, p, rng):
    return np.clip(x + rng.normal(0.0, p["sigma"], x.shape).astype(np.float32), 0, 1)


def motion_blur(x, p, rng):
    angle = float(rng.uniform(-45, 45))
    k = _line_kernel(p["radius"], p["sigma"], angle)
    return np.clip(cv2.filter2D(x, -1, k), 0, 1)


def brightness(x, p, rng):
    hsv = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_RGB2HSV_FULL).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] + p["delta"] * 255.0, 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)
    return out.astype(np.float32) / 255.0


def jpeg_compression(x, p, rng):
    buf = io.BytesIO()
    Image.fromarray((x * 255).round().astype(np.uint8)).save(
        buf, format="JPEG", quality=p["quality"], subsampling=0)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), np.float32) / 255.0


def pixelate(x, p, rng):
    h, w = x.shape[:2]
    nh, nw = max(1, int(h * p["factor"])), max(1, int(w * p["factor"]))
    small = cv2.resize(x, (nw, nh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def glass_blur(x, p, rng):
    sigma = p["sigma"]
    out = cv2.GaussianBlur(x, (0, 0), sigmaX=max(sigma, 1e-6))
    delta = int(p["max_delta"])
    h, w = out.shape[:2]
    for _ in range(int(p["iters"])):
        ys = np.arange(delta, h - delta)
        xs = np.arange(delta, w - delta)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        dy = rng.integers(-delta, delta + 1, size=yy.shape, endpoint=True)
        dx = rng.integers(-delta, delta + 1, size=yy.shape, endpoint=True)
        y2 = np.clip(yy + dy, 0, h - 1)
        x2 = np.clip(xx + dx, 0, w - 1)
        tmp = out[yy, xx].copy()
        out[yy, xx] = out[y2, x2]
        out[y2, x2] = tmp
    return np.clip(cv2.GaussianBlur(out, (0, 0), sigmaX=max(sigma, 1e-6)), 0, 1)


def defocus_blur(x, p, rng):
    k = _disk(p["radius"], p["alias_blur"])
    return np.clip(cv2.filter2D(x, -1, k), 0, 1)


_OPS = {"fog": fog, "gaussian_noise": gaussian_noise, "motion_blur": motion_blur,
        "brightness": brightness, "jpeg_compression": jpeg_compression,
        "pixelate": pixelate, "glass_blur": glass_blur, "defocus_blur": defocus_blur}


def parse_condition(name: str):
    """'fog+gaussian_noise_3' -> (('fog', 'gaussian_noise'), 3)."""
    if name == "clean":
        return (), None
    body, sev = name.rsplit("_", 1)
    return tuple(body.split("+")), int(sev)


def degrade(x: np.ndarray, condition: str, severity: int | None = None, *, rng=None):
    """Apply one protocol condition to a float32 224x224x3 image in [0, 1]."""
    fams, sev = parse_condition(condition)
    if not fams:
        return np.asarray(x, np.float32)
    if severity is not None and int(severity) != sev:
        raise ValueError(f"condition {condition!r} carries severity {sev}")
    rng = np.random.default_rng(0) if rng is None else rng
    y = np.asarray(x, np.float32)
    for fam in fams:                      # pairs apply in their listed order
        y = _OPS[fam](y, params(fam, sev), rng)
    return np.clip(y, 0, 1)


def load_image(path, size: int = INPUT_SIZE) -> np.ndarray:
    """The one preprocessing: RGB, bilinear resize to size x size, float32/255."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, np.float32) / 255.0


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    families: tuple
    severity: int | None


def specs():
    return [ConditionSpec(c, *parse_condition(c)) for c in CONDITIONS]

# -*- coding: utf-8 -*-
"""Task C: real degraded vs simulated augmentation outputs on the restored proxy input."""
import csv, hashlib, importlib.util, json, sys, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/figure1_real_vs_simulated'
EXT = M / 'outputs/sdfc_external_20261122'
ZIP = M / 'Figure1_Restored_Proxy_Review.zip'
CASES = ['A01', 'A02', 'A04']
SEEDS = [17, 29, 43]
MAIN = 17
sys.path[:0] = [str(M / 'src'), str(EXT), str(M / 'outputs/sdfc_comparison_completion_20261122')]
from maritime_robust.t0_field import T0FieldAugment, BANK_SHA256  # noqa: E402
from maritime_robust.cifar_field_estimator import gaussian_kernels  # noqa: E402
from maritime_robust.t0_field import load_bank, DEFAULT_BANK  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def lm(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def extract():
    root = M / 'figure1_restoration_review'
    if not root.is_dir():
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(M)
    return root


def load224(p):
    im = Image.open(p).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(im).copy()


def to_t(a):
    return torch.from_numpy(a).permute(2, 0, 1)[None].float() / 255


def save_img(t, p):
    a = (t[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(a).save(p)


def build():
    ops = {}
    ops['augmix'] = T.AugMix(severity=3, mixture_width=3, chain_depth=-1, alpha=1., all_ops=False,
                             interpolation=T.InterpolationMode.BILINEAR, fill=[128] * 3)
    try:
        a = lm('c_prime_d', EXT / 'vendor/prime/utils/diffeomorphism.py')
        c = lm('c_prime_c', EXT / 'vendor/prime/utils/color_jitter.py')
        r = lm('c_prime_r', EXT / 'vendor/prime/utils/rand_filter.py')
        pm = lm('c_prime', EXT / 'vendor/prime/utils/prime.py')
        dops = [a.Diffeo(1., 1., 1., 1., 2, 500, 1., stochastic=True),
                c.RandomSmoothColor(500, .05, 20, stochastic=True),
                r.RandomFilter(3, 4., stochastic=True)]
        ops['prime'] = pm.GeneralizedPRIMEModule(torch.nn.Identity(), pm.PRIMEAugModule(dops),
                                                 mixture_width=3, mixture_depth=-1, no_jsd=True)
    except Exception as e:
        ops['prime'] = e
    try:
        m = lm('c_layermix', M / 'outputs/sdfc_comparison_completion_20261122/layermix_adapter.py')
        ops['layermix'] = (m.make_layermix(), m.apply_layermix)
    except Exception as e:
        ops['layermix'] = e
    ops['sdfc'] = T0FieldAugment(device='cpu', expect_sha256=BANK_SHA256)
    return ops


def sd(*v):
    return int.from_bytes(hashlib.sha256(str(v).encode()).digest()[:8], 'little') % (2 ** 63 - 1)


def sdfc_render(op, x, fields, seed):
    """Replicate T0FieldAugment.render while capturing fields and stage intermediates."""
    bank = load_bank(DEFAULT_BANK, BANK_SHA256)
    k = torch.as_tensor(bank['K']); n = torch.as_tensor(bank['N']); sg = torch.as_tensor(bank['sigma'])
    ker = gaussian_kernels(torch.as_tensor(bank['blur']))
    g = torch.Generator().manual_seed(seed)
    value = x.clone(); b, c, h, w = value.shape
    rec = {'fields': fields, 'seed': seed, 'stages': []}
    for si in range(fields):
        picks = torch.randint(int(k.shape[0]), (b,), generator=g)
        kk = F.interpolate(k[picks], size=(h, w), mode='bilinear', align_corners=False)
        nn = F.interpolate(n[picks], size=(h, w), mode='bilinear', align_corners=False)
        kernels = ker[picks].repeat_interleave(c, 0)
        padded = F.pad(value.reshape(1, b * c, h, w), (5, 5, 5, 5), mode='replicate')
        after_blur = F.conv2d(padded, kernels, groups=b * c).reshape(b, c, h, w).clamp(0, 1)
        after_kn = (kk * after_blur + nn).clamp(0, 1)
        noise = torch.randn(after_kn.shape, generator=g)
        value = (after_kn + noise * sg[picks, None, None, None]).clamp(0, 1)
        rec['stages'].append(dict(field_index=int(picks[0]), sigma=float(sg[picks[0]]),
                                  k=kk[0, 0].numpy(), n=nn[0].numpy(),
                                  kernel=kernels[0].numpy(),
                                  after_blur=after_blur[0].numpy(), after_kn=after_kn[0].numpy(),
                                  after_noise=value[0].numpy()))
    return value, rec


def main():
    root = extract()
    OUT.mkdir(parents=True, exist_ok=True)
    ops = build()
    rows, cfg = [], {'seeds': SEEDS, 'main_seed': MAIN, 'input': 'restored_proxy.png resized 224 bilinear',
                     'bank_sha256': BANK_SHA256, 'methods': {}, 'failures': {}}
    for k, v in ops.items():
        cfg['methods'][k] = ('unavailable' if isinstance(v, Exception) else
                             'torchvision AugMix s3 w3 d-1 a1 all_ops=False' if k == 'augmix' else
                             'author LadderMix adapter' if k == 'layermix' else
                             'vendored PRIME, no JSD, ImageNet operator settings' if k == 'prime' else
                             'T0FieldAugment, p forced 1, fields 1/2')
        if isinstance(v, Exception):
            cfg['failures'][k] = repr(v)
    tiles = []
    for case in CASES:
        d = root / case
        real = next(d.glob('real_degraded.*'))
        restored = d / 'restored_proxy.png'
        inp = load224(restored)
        outdir = OUT / case
        outdir.mkdir(parents=True, exist_ok=True)
        Image.open(real).convert('RGB').save(outdir / f'{case}_real_degraded.png')
        Image.open(restored).convert('RGB').save(outdir / f'{case}_restored_reference.png')
        Image.fromarray(inp).save(outdir / f'{case}_input_224.png')
        x = to_t(inp)
        tiles.append((f'{case} real', Image.open(real).convert('RGB')))
        tiles.append((f'{case} restored->224', Image.fromarray(inp)))
        for seed in SEEDS:
            tag = f's{seed}'
            # augmix
            try:
                torch.manual_seed(sd(case, seed, 'augmix'))
                z = ops['augmix']((x[0] * 255).round().to(torch.uint8)).float()[None] / 255
                save_img(z, outdir / f'augmix_{tag}.png')
                rows.append(dict(case=case, method='AugMix', seed=seed, file=f'{case}/augmix_{tag}.png',
                                 is_main=int(seed == MAIN), note='image-space, torchvision AugMix s3'))
            except Exception as e:
                cfg['failures'][f'augmix_{case}_{seed}'] = repr(e)
            # layermix
            try:
                f, apply = ops['layermix']
                torch.manual_seed(sd(case, seed, 'layermix'))
                z = apply(f, x.clone(), [sd(case, seed, 'lm')])
                save_img(z, outdir / f'layermix_{tag}.png')
                rows.append(dict(case=case, method='LadderMix', seed=seed, file=f'{case}/layermix_{tag}.png',
                                 is_main=int(seed == MAIN), note='author LadderMix bank'))
            except Exception as e:
                cfg['failures'][f'layermix_{case}_{seed}'] = repr(e)
            # prime
            try:
                torch.manual_seed(sd(case, seed, 'prime'))
                with torch.no_grad():
                    z = ops['prime'](x.clone().cuda()).cpu()
                save_img(z, outdir / f'prime_{tag}.png')
                rows.append(dict(case=case, method='PRIME', seed=seed, file=f'{case}/prime_{tag}.png',
                                 is_main=int(seed == MAIN), note='image-space, CE recipe'))
            except Exception as e:
                cfg['failures'][f'prime_{case}_{seed}'] = repr(e)
            for fld, nm in ((1, 'SDFC_single_stage'), (2, 'SDFC_two_stage')):
                try:
                    z, rec = sdfc_render(ops['sdfc'], x, fld, sd(case, seed, 'sdfc', fld))
                    save_img(z, outdir / f'{nm.lower()}_{tag}.png')
                    np.savez_compressed(outdir / f'{nm.lower()}_{tag}_fields.npz',
                                        fields=fld, seed=rec['seed'],
                                        **{f'stage{i}_{k}': v for i, st in enumerate(rec['stages'])
                                           for k, v in st.items()})
                    rows.append(dict(case=case, method=nm, seed=seed, file=f'{case}/{nm.lower()}_{tag}.png',
                                     is_main=int(seed == MAIN), note='K/N fields saved in *_fields.npz'))
                except Exception as e:
                    cfg['failures'][f'{nm}_{case}_{seed}'] = repr(e)
        tiles.append((f'{case} AugMix s17', Image.open(outdir / 'augmix_s17.png')))
        tiles.append((f'{case} LadderMix s17', Image.open(outdir / 'layermix_s17.png')))
        tiles.append((f'{case} PRIME s17', Image.open(outdir / 'prime_s17.png')))
        tiles.append((f'{case} SDFC 1-stage s17', Image.open(outdir / 'sdfc_single_stage_s17.png')))
        tiles.append((f'{case} SDFC 2-stage s17', Image.open(outdir / 'sdfc_two_stage_s17.png')))
    with open(OUT / 'manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['case', 'method', 'seed', 'file', 'is_main', 'note', 'sha256'])
        w.writeheader()
        for r in rows:
            r['sha256'] = sha(OUT / r['file'])
            w.writerow(r)
    (OUT / 'generation_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    cols = 8
    cell = 200
    nrow = int(np.ceil(len(tiles) / cols))
    canvas = Image.new('RGB', (cols * cell, nrow * (cell + 22) + 24), (255, 255, 255))
    from PIL import ImageDraw
    dr = ImageDraw.Draw(canvas)
    dr.text((6, 6), 'Figure 1: real degraded vs simulated augmentations (restored proxy as common input)', fill=(0, 0, 0))
    for i, (lab, im) in enumerate(tiles):
        r0, c0 = divmod(i, cols)
        y = 24 + r0 * (cell + 22); x = c0 * cell
        canvas.paste(im.convert('RGB').resize((cell - 8, cell - 8), Image.Resampling.LANCZOS), (x + 4, y))
        dr.text((x + 4, y + cell - 4), lab[:34], fill=(0, 0, 0))
    canvas.save(OUT / 'contact_sheet.png')
    (OUT / 'README.md').write_text(
        '# Figure 1: real degraded vs simulated augmentation outputs\n\n'
        'Common input = `restored_proxy.png` (restored reference from the uploaded review package), '
        'resized to 224x224 with bilinear interpolation (same preprocessing as training).\n\n'
        f'Seeds: {SEEDS} (main figure seed = {MAIN}); every seed is kept.\n\n'
        'Methods: AugMix (torchvision s3/w3/d-1), LadderMix (author adapter + bank; code alias `layermix`), '
        'PRIME (vendored official operator, CE recipe, no JSD), SDFC single-stage and two-stage '
        '(frozen bank, p forced to 1 for visualisation; training uses p=0.5).\n\n'
        'SDFC fields and stage intermediates (K, N, 11x11 kernel, sigma, after-blur, after-K/N, after-noise) '
        'are stored per case/seed in `<method>_s<seed>_fields.npz`.\n\n'
        'No sharpening, colour grading or beautification was applied; the real degraded images are copied '
        'unchanged. No parameter was fitted to the real degraded image.\n', encoding='utf-8')
    print('rows', len(rows), 'failures', len(cfg['failures']))
    print(json.dumps(cfg['failures'], indent=0)[:600])


if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-
"""Experiment C: FGSRCS protocol-matched comparison, and the matching FGSC-23 baselines.

Arms: clean | prism | augmix_jsd | prime_ce | layermix
Datasets: fgsrcs (17 classes, Fit 2585 / Val 863) | fgsc23 (23 classes, Fit 2769 / Val 486)

Same backbone/optimizer/budget/selection as the locked ResNet-50 20-epoch protocol.
Evaluation: clean + haze/cloud/glare x 3,5 (shifted, root 991) + 4 compound chains (root 23991).
"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import argparse, csv, fcntl, hashlib, importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms as T
from sklearn.metrics import f1_score

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
EXT = M / 'outputs/sdfc_external_20261122'
RUNS = OUT / 'runs'
sys.path[:0] = [str(M / 'src'), str(EXT),
                str(M / 'outputs/sdfc_comparison_completion_20261122'),
                str(M / 'outputs/sdfc_research_round2_20261122')]
from prism.render import PRISMCompositor, FIELD_BANK_SHA256  # noqa: E402
from prism.degradations import corrupt  # noqa: E402
from online_pair_control import seed, rectangle  # noqa: E402

ARMS = ['clean', 'prism', 'prism1', 'augmix_jsd', 'prime_ce', 'layermix']
CHAINS = {'haze3_then_glare3': [['haze', 3], ['glare', 3]],
          'glare3_then_haze3': [['glare', 3], ['haze', 3]],
          'cloud3_then_glare3': [['cloud', 3], ['glare', 3]],
          'glare3_then_cloud3': [['glare', 3], ['cloud', 3]]}
WEATHER = [f'{k}_{v}' for k in ('haze', 'cloud', 'glare') for v in (3, 5)]
CONDS = ['clean'] + WEATHER + list(CHAINS)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(p, v):
    p = Path(p); q = p.with_suffix(p.suffix + '.tmp')
    q.write_text(json.dumps(v, indent=2)); q.replace(p)


def load_module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def load224(path):
    im = Image.open(path).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(im).copy()


def data(dataset):
    if dataset == 'fgsc23':
        rows = list(csv.DictReader(open(M / 'data/fgsc23/split_manifest.csv')))
        val = [r for r in rows if r['split'] == 'val']
        vh = {r['sha256'] for r in val}
        fit = [r for r in rows if r['split'] == 'fit' and r['sha256'] not in vh]
        c2i = {v: int(k) for k, v in json.load(open(M / 'data/fgsc23/class_to_idx.json')).items()}
        for r in fit + val:
            r['label'] = c2i[r['class_name']]
            base = 'train' if r['split'] in ('fit', 'val') else 'test'
            from pathlib import PurePosixPath
            nm = PurePosixPath(r['path']).name
            p = M / 'data/raw/fgsc23/FGSC-23' / base / str(r['label']) / nm
            r['abs'] = str(p if p.is_file() else sorted((M / 'data/raw/fgsc23/FGSC-23' / base).glob(f'*/{nm}'))[0])
        nclass = 23
    else:
        rows = [json.loads(l) for l in open(M / 'data/manifests/fgsrcs_fitval.jsonl')]
        fit = [r for r in rows if r['split'] == 'fit']
        val = [r for r in rows if r['split'] == 'val']
        for r in rows:
            r['abs'] = str(M / r['path'])
        nclass = 17
    return fit, val, nclass


def build_ops(arm):
    if arm == 'augmix_jsd':
        return T.AugMix(severity=3, mixture_width=3, chain_depth=-1, alpha=1., all_ops=False,
                        interpolation=T.InterpolationMode.BILINEAR, fill=[128] * 3)
    if arm == 'prime_ce':
        p = EXT / 'vendor/prime/utils'
        d = load_module('c_prime_d', p / 'diffeomorphism.py')
        c = load_module('c_prime_c', p / 'color_jitter.py')
        r = load_module('c_prime_r', p / 'rand_filter.py')
        a = load_module('c_prime', p / 'prime.py')
        ops = [d.Diffeo(1., 1., 1., 1., 2, 500, 1., stochastic=True),
               c.RandomSmoothColor(500, .05, 20, stochastic=True),
               r.RandomFilter(3, 4., stochastic=True)]
        return a.GeneralizedPRIMEModule(torch.nn.Identity(), a.PRIMEAugModule(ops),
                                        mixture_width=3, mixture_depth=-1, no_jsd=True)
    if arm == 'layermix':
        m = load_module('c_layermix', M / 'outputs/sdfc_comparison_completion_20261122/layermix_adapter.py')
        return (m.make_layermix(), m.apply_layermix)
    if arm in ('prism', 'prism1'):
        return PRISMCompositor(device='cpu', expect_sha256=FIELD_BANK_SHA256)
    return None


def to_u8(x):
    return (x * 255).round().clamp(0, 255).to(torch.uint8)


def augment(x, ids, arm, op, s, ep, view=0):
    if arm == 'clean':
        return x
    z = x.clone()
    if arm in ('prism', 'prism1'):
        nf = 2 if arm == 'prism' else 1
        for j, i in enumerate(ids):
            if np.random.default_rng(seed(s, ep, int(i), 'gate')).random() < .5:
                z[j:j + 1] = op.render(x[j:j + 1], torch.Generator().manual_seed(
                    seed(s, ep, int(i), 'field')), fields=nf)
    elif arm in ('augmix_jsd',):
        for j, i in enumerate(ids):
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed(s, ep, int(i), arm, view, 'augmentation'))
                z[j] = op(to_u8(x[j])).float() / 255
    elif arm == 'prime_ce':
        for j, i in enumerate(ids):
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed(s, ep, int(i), arm, view, 'augmentation'))
                z[j:j + 1] = op(x[j:j + 1].cuda()).cpu()
    elif arm == 'layermix':
        f, apply = op
        for j, i in enumerate(ids):
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed(s, ep, int(i), arm, view, 'augmentation'))
                z[j:j + 1] = apply(f, x[j:j + 1], [seed(s, ep, int(i), 'layermix')])
    return z


def eval_set(condition, valid, rows):
    out = []
    for r, im in zip(rows, valid):
        img = Image.fromarray(im)
        if condition == 'clean':
            out.append(im); continue
        if condition in CHAINS:
            z = img
            for idx, (k, v) in enumerate(CHAINS[condition]):
                z, _ = corrupt(z, k, v, seed(23991, r['path'], condition, idx), domain='shifted')
        else:
            k, v = condition.split('_')
            z, _ = corrupt(img, k, int(v), seed(991, r['path'], condition), domain='shifted')
        out.append(np.asarray(z))
    return np.stack(out)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(2.0 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    fit, val, nclass = data(a.dataset)
    if a.smoke_data:
        fit, val = fit[:48], val[:32]
    tag = a.tag or ('smoke' if a.epochs < 20 else 'official')
    out = RUNS / f'{a.dataset}_{a.arm}_s{a.seed}_{a.epochs}ep_{tag}'
    out.mkdir(parents=True, exist_ok=True)
    lk = (out / 'run.lock').open('w'); fcntl.flock(lk, fcntl.LOCK_EX)
    if (out / 'complete.json').exists():
        print('already complete', out); return
    m = models.resnet50(weights=None)
    wpath = M / 'artifacts/weights/checkpoints/resnet50-11ad3fa6.pth'
    m.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True))
    m.requires_grad_(False)
    m.fc = torch.nn.Linear(m.fc.in_features, nclass)
    m.layer4.requires_grad_(True)
    torch.nn.init.xavier_uniform_(m.fc.weight); torch.nn.init.zeros_(m.fc.bias)
    m.cuda()
    head = list(m.fc.parameters()); hids = {id(p) for p in head}
    back = [p for p in m.parameters() if p.requires_grad and id(p) not in hids]
    init = hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in m.state_dict().values())).hexdigest()
    train = np.stack([load224(r['abs']) for r in fit])
    valid = np.stack([load224(r['abs']) for r in val])
    vy = np.array([int(r['label']) for r in val])
    y = torch.tensor([int(r['label']) for r in fit], device='cuda')
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    t = lambda arr: torch.from_numpy(np.array(arr, copy=True)).permute(0, 3, 1, 2).float() / 255

    @torch.no_grad()
    def evaluate(arr):
        m.eval(); ll = []
        for st in range(0, len(arr), 8):
            with torch.autocast('cuda', dtype=torch.float16):
                l = m((t(arr[st:st + 8]).cuda() - mean) / std)
            ll.append(l.float().cpu().numpy())
        p = ll and np.concatenate(ll).argmax(1)
        return {'macro_f1': float(f1_score(vy, p, labels=list(range(nclass)), average='macro', zero_division=0)),
                'accuracy': float((p == vy).mean()),
                'per_class_f1': f1_score(vy, p, labels=list(range(nclass)), average=None, zero_division=0).tolist()}, \
               np.concatenate(ll)

    op = build_ops(a.arm)
    save(out / 'protocol.json', dict(dataset=a.dataset, arm=a.arm, seed=a.seed, epochs=a.epochs, tag=tag,
                                     nclass=nclass, fit=len(fit), val=len(val), gate=.5, fields=(2 if a.arm == 'prism' else 1 if a.arm == 'prism1' else 0),
                                     bank_sha256=FIELD_BANK_SHA256 if a.arm in ('prism', 'prism1') else None,
                                     pretrained=str(wpath), pretrained_sha256=sha(wpath),
                                     initial_state_sha256=init, runner_sha256=sha(__file__),
                                     conditions=CONDS, weather_root=991, compound_root=23991,
                                     split_manifest=sha(M / 'data/fgsc23/split_manifest.csv') if a.dataset == 'fgsc23'
                                     else sha(M / 'data/manifests/fgsrcs_fitval.jsonl')))
    save(out / 'initial_clean.json', evaluate(valid)[0])
    opt = torch.optim.AdamW([{'params': head, 'lr': 1e-4}, {'params': back, 'lr': 5e-5}], weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler('cuda')
    curves = []; best = -1; best_ep = 0; started = time.time()
    for ep in range(1, a.epochs + 1):
        m.eval(); m.layer4.train(); m.fc.train()
        order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed(a.seed, ep, 'order'))).numpy()
        tot = 0.0
        for st in range(0, len(order), 32):
            big = order[st:st + 32]; opt.zero_grad(set_to_none=True)
            chunks = list(np.array_split(big, max(1, int(np.ceil(len(big) / 4)))))
            for ids in chunks:
                x = t(train[ids])
                z = augment(x, ids, a.arm, op, a.seed, ep)
                yb = y[ids]
                with torch.autocast('cuda', dtype=torch.float16):
                    if a.arm == 'augmix_jsd':
                        z2 = augment(x, ids, a.arm, op, a.seed, ep, 1)
                        l0, l1, l2 = m((torch.cat([x, z, z2]).cuda() - mean) / std).float().chunk(3)
                        pp = [l.softmax(1) for l in (l0, l1, l2)]; mix = sum(pp) / 3
                        js = sum((p * (p.clamp_min(1e-8).log() - mix.clamp_min(1e-8).log())).sum(1).mean()
                                 for p in pp) / 3
                        loss = F.cross_entropy(l0, yb) + 12 * js
                    else:
                        loss = F.cross_entropy(m((z.cuda() - mean) / std).float(), yb)
                assert torch.isfinite(loss)
                scaler.scale(loss * len(ids) / len(big)).backward(); tot += float(loss.detach()) * len(ids)
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(head + back, 5)
            scaler.step(opt); scaler.update()
        sched.step()
        v, _ = evaluate(valid); v.pop('per_class_f1')
        v.update(epoch=ep, loss=tot / len(fit), seconds=time.time() - started)
        curves.append(v); save(out / 'curves.json', curves)
        if v['macro_f1'] > best:
            best = v['macro_f1']; best_ep = ep
            torch.save({k: q.cpu() for k, q in m.state_dict().items()}, out / 'best.pt')
        print('EPOCH', a.dataset, a.arm, a.seed, ep, round(v['macro_f1'], 5), flush=True)
    training = time.time() - started
    m.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True))
    ev, logits = {}, {}
    for c in CONDS:
        ev[c], logits[c] = evaluate(eval_set(c, valid, val))
        print('COND', a.dataset, a.arm, a.seed, c, round(ev[c]['macro_f1'], 4), flush=True)
    np.savez_compressed(out / 'predictions.npz', labels=vy,
                        image_ids=np.array([r['path'] for r in val]), **logits)
    save(out / 'complete.json', dict(dataset=a.dataset, arm=a.arm, seed=a.seed, epochs=a.epochs, tag=tag,
                                     best_epoch=best_ep, evaluation=ev,
                                     clean_macro_f1=ev['clean']['macro_f1'],
                                     weather_macro_f1=float(np.mean([ev[c]['macro_f1'] for c in WEATHER])),
                                     compound_macro_f1=float(np.mean([ev[c]['macro_f1'] for c in CHAINS])),
                                     weather_oa=float(np.mean([ev[c]['accuracy'] for c in WEATHER])),
                                     compound_oa=float(np.mean([ev[c]['accuracy'] for c in CHAINS])),
                                     training_seconds=training, wall_seconds=time.time() - started,
                                     peak_gpu_GiB=torch.cuda.max_memory_allocated() / 1024 ** 3,
                                     checkpoint_sha256=sha(out / 'best.pt')))
    print('COMPLETE', a.dataset, a.arm, a.seed, json.load(open(out / 'complete.json'))['compound_macro_f1'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['fgsc23', 'fgsrcs'], required=True)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--tag', default='')
    p.add_argument('--smoke-data', action='store_true')
    main(p.parse_args())

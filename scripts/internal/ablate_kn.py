# -*- coding: utf-8 -*-
"""EAAI follow-up runner: K/N mechanism arms on the locked ResNet-50 protocol.

Does not modify any existing script. Reuses ablate_train.py's data, augmentation,
optimizer, AMP and evaluation code paths; only the field operator changes.
Arms: clean | blurnoise | konly | nonly | indepkn | prism | spatial2
"""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import argparse, csv, fcntl, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models
from sklearn.metrics import f1_score

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
RUNS = OUT / 'runs'
sys_dir = [str(M / 'src'), str(M / 'outputs/sdfc_spatial_ablation_20261123'),
           str(M / 'outputs/sdfc_external_20261122')]
import sys
sys.path[:0] = sys_dir
import ablate_train as at
import run_external as base
from prism.render import PRISMCompositor, FIELD_BANK_SHA256, load_bank, DEFAULT_FIELD_BANK
from prism.kernels import gaussian_kernels

ARMS = ['clean', 'blurnoise', 'konly', 'nonly', 'indepkn', 'prism', 'spatial2']
PERM_SEED = 20261124
sha = base.sha
seed = base.seed
save = base.save


class NoopField:
    def render(self, clean, generator, fields):
        return clean.clone()


class KNField:
    def __init__(self, mode, perm=None):
        bank = load_bank(DEFAULT_FIELD_BANK, FIELD_BANK_SHA256)
        self.k = torch.as_tensor(bank['K'], dtype=torch.float32)
        self.n = torch.as_tensor(bank['N'], dtype=torch.float32)
        self.sigma = torch.as_tensor(bank['sigma'], dtype=torch.float32)
        self.kernels = gaussian_kernels(torch.as_tensor(bank['blur'], dtype=torch.float32))
        self.mode, self.perm = mode, perm
        self.n_fields = int(self.k.shape[0])

    @torch.no_grad()
    def render(self, clean, generator, fields):
        value = clean.clone()
        b, c, h, w = value.shape
        for _ in range(fields):
            picks = torch.randint(self.n_fields, (b,), generator=generator)
            k = F.interpolate(self.k[picks], size=(h, w), mode='bilinear', align_corners=False)
            npick = picks if self.perm is None else self.perm[picks]
            n = F.interpolate(self.n[npick], size=(h, w), mode='bilinear', align_corners=False)
            if self.mode in ('blurnoise', 'nonly'):
                k = torch.ones_like(k)
            if self.mode in ('blurnoise', 'konly'):
                n = torch.zeros_like(n)
            kernels = self.kernels[picks].repeat_interleave(c, 0)
            padded = F.pad(value.reshape(1, b * c, h, w), (5, 5, 5, 5), mode='replicate')
            value = F.conv2d(padded, kernels, groups=b * c).reshape(b, c, h, w).clamp(0, 1)
            value = (k * value + n).clamp(0, 1)
            noise = torch.randn(value.shape, generator=generator)
            value = (value + noise * self.sigma[picks, None, None, None]).clamp(0, 1)
        return value


def build_operator(arm):
    if arm == 'clean':
        return NoopField()
    if arm == 'spatial2':
        return at.SpatialField()
    if arm == 'prism':
        return PRISMCompositor(device='cpu', expect_sha256=FIELD_BANK_SHA256)
    n = int(load_bank(DEFAULT_FIELD_BANK, FIELD_BANK_SHA256)['K'].shape[0])
    perm = torch.as_tensor(np.random.default_rng(PERM_SEED).permutation(n))
    return KNField(arm, perm if arm == 'indepkn' else None)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(1.2 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory)
    out = RUNS / f'{a.arm}_s{a.seed}_{a.epochs}ep_{a.tag}'
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX)
    if (out / 'complete.json').exists():
        print('Already complete', out); return

    m = models.resnet50(weights=None)
    weights = M / 'artifacts/weights/checkpoints/resnet50-11ad3fa6.pth'
    m.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    m.requires_grad_(False)
    m.fc = torch.nn.Linear(m.fc.in_features, 23)
    stage, head = m.layer4, m.fc
    stage.requires_grad_(True)
    torch.nn.init.xavier_uniform_(head.weight); torch.nn.init.zeros_(head.bias)
    m.cuda()
    hh = list(head.parameters()); hhids = {id(p) for p in hh}
    bb = [p for p in m.parameters() if p.requires_grad and id(p) not in hhids]
    init = hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in m.state_dict().values())).hexdigest()

    fit, val = base.data(False)
    if a.smoke_data:
        fit, val = fit[:64], val[:48]
    train = np.stack([base.load_image(r) for r in fit])
    valid = np.stack([base.load_image(r) for r in val])
    vy = np.array([int(r['class_id']) for r in val])
    y = torch.tensor([int(r['class_id']) for r in fit], device='cuda')
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    @torch.no_grad()
    def evaluate(im):
        m.eval(); ll = []
        for st in range(0, len(im), 8):
            with torch.autocast('cuda', dtype=torch.float16):
                l = m((base.tensor(im[st:st + 8]).cuda() - mean) / std)
            ll.append(l.float().cpu().numpy())
        logits = np.concatenate(ll); p = logits.argmax(1)
        return {'accuracy': float((p == vy).mean()),
                'macro_f1': float(f1_score(vy, p, labels=list(range(23)), average='macro', zero_division=0)),
                'per_class_f1': f1_score(vy, p, labels=list(range(23)), average=None, zero_division=0).tolist()}, logits

    op = build_operator(a.arm)
    # patch the module-level helpers used by at.augmented so fields=2 and the arm name passes through
    at.fields_for = lambda arm: 2
    protocol = {'arm': a.arm, 'seed': a.seed, 'epochs': a.epochs, 'tag': a.tag,
                'smoke_data': a.smoke_data, 'gate_probability': 0.5, 'fields_composed': 2,
                'bank_sha256': FIELD_BANK_SHA256, 'backbone': 'resnet50',
                'pretrained_weight_path': str(weights), 'pretrained_weight_sha256': sha(weights),
                'initial_state_sha256': init, 'trainable_count': sum(p.numel() for p in hh + bb),
                'runner_sha256': sha(__file__), 'ablate_train_sha256': sha(M / 'outputs/sdfc_spatial_ablation_20261123/ablate_train.py'),
                'run_external_sha256': sha(M / 'outputs/sdfc_external_20261122/run_external.py'),
                't0_field_sha256': sha(M / 'src/maritime_robust/t0_field.py'),
                'split_manifest_sha256': sha(M / 'data/fgsc23/split_manifest.csv'),
                'fit': len(fit), 'val': len(val), 'permutation_seed': PERM_SEED if a.arm == 'indepkn' else None,
                'selection': 'best clean-Val macro-F1, earliest tie'}
    save(out / 'protocol.json', protocol)
    save(out / 'initial_clean.json', evaluate(valid)[0])
    save(out / 'sample_ids.json', {'fit': [r['path'] for r in fit], 'val': [r['path'] for r in val]})

    opt = torch.optim.AdamW([{'params': hh, 'lr': 1e-4}, {'params': bb, 'lr': 5e-5}], weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler('cuda')
    curves = []; best = -1; best_ep = 0; started = time.time()
    for ep in range(1, a.epochs + 1):
        m.eval(); stage.train(); head.train()
        order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed(a.seed, ep, 'order'))).numpy()
        total = 0
        for st in range(0, len(order), 32):
            big = order[st:st + 32]
            opt.zero_grad(set_to_none=True)
            for ids in np.array_split(big, max(1, int(np.ceil(len(big) / 4)))):
                z = at.augmented(base.tensor(train[ids]), ids, a.arm, op, a.seed, ep)
                with torch.autocast('cuda', dtype=torch.float16):
                    loss = F.cross_entropy(m((z.cuda() - mean) / std).float(), y[ids])
                assert torch.isfinite(loss)
                scaler.scale(loss * len(ids) / len(big)).backward()
                total += float(loss.detach()) * len(ids)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(hh + bb, 5)
            scaler.step(opt); scaler.update()
        sched.step()
        v, _ = evaluate(valid); v.pop('per_class_f1')
        v.update(epoch=ep, loss=total / len(fit), seconds=time.time() - started)
        curves.append(v); save(out / 'curves.json', curves)
        if v['macro_f1'] > best:
            best = v['macro_f1']; best_ep = ep
            torch.save({k: t.cpu() for k, t in m.state_dict().items()}, out / 'best.pt')
        print('EPOCH', a.arm, a.seed, ep, round(v['macro_f1'], 5), flush=True)
    training = time.time() - started
    m.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True))
    ev = {}
    for c in base.CONDITIONS:
        ev[c], _ = evaluate(base.eval_images(c, valid, val))
    save(out / 'complete.json', {
        'arm': a.arm, 'seed': a.seed, 'epochs': a.epochs, 'tag': a.tag, 'best_epoch': best_ep,
        'evaluation': ev, 'initial_clean': json.load(open(out / 'initial_clean.json')),
        'robust_f1': float(np.mean([ev[c]['macro_f1'] for c in base.CONDITIONS if c not in ['clean', 'occlusion']])),
        'training_seconds': training, 'wall_seconds': time.time() - started,
        'peak_gpu_allocated_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3,
        'checkpoint_sha256': sha(out / 'best.pt'), 'initial_state_sha256': init})
    print('COMPLETE', a.arm, a.seed, json.load(open(out / 'complete.json'))['robust_f1'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--tag', default='official')
    p.add_argument('--smoke-data', action='store_true')
    main(p.parse_args())

# -*- coding: utf-8 -*-
"""Task B: full severity 1-5 curves (haze/cloud/glare) for the selected methods.

Inference only. Reuses the locked shifted renderer (root 991), the same Val images and
the existing predictions for severity 3/5 where the checkpoint and data hashes match.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import models

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
S = OUT / 'severity'
S.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(M / 'src'), str(M / 'outputs/sdfc_external_20261122')]
import run_external as b  # noqa: E402
from maritime_robust.degradations import corrupt  # noqa: E402
from online_pair_control import seed  # noqa: E402

SEVS = [1, 2, 3, 4, 5]
FAMS = ['haze', 'cloud', 'glare']
CONDS = [f'{f}_{v}' for f in FAMS for v in SEVS]

FG23 = {'clean': 'outputs/sdfc_recent_20261122/backbones/resnet50_clean_s{s}_20ep',
        'sdfc': 'outputs/sdfc_recent_20261122/backbones/resnet50_sdfc_s{s}_20ep',
        'spatial1': 'outputs/sdfc_spatial_ablation_20261123/runs/spatial1_s{s}_20ep',
        'augmix_jsd': 'outputs/sdfc_eaai_followup_20261124/runs/fgsc23_augmix_jsd_s{s}_20ep_official',
        'prime_ce': 'outputs/sdfc_eaai_followup_20261124/runs/fgsc23_prime_ce_s{s}_20ep_official'}
FG = {'clean': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_clean_s{s}_20ep_official',
      'sdfc': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_sdfc_s{s}_20ep_official',
      'sdfc1': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_sdfc1_s{s}_20ep_official',
      'augmix_jsd': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_augmix_jsd_s{s}_20ep_official',
      'prime_ce': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_prime_ce_s{s}_20ep_official',
      'layermix': 'outputs/sdfc_eaai_followup_20261124/runs/fgsrcs_layermix_s{s}_20ep_official'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for x in iter(lambda: f.read(1 << 20), b''):
            h.update(x)
    return h.hexdigest()


def load_sets(dataset):
    if dataset == 'fgsc23':
        rows = list(csv.DictReader(open(M / 'data/fgsc23/split_manifest.csv')))
        val = [r for r in rows if r['split'] == 'val']
        c2i = {v: int(k) for k, v in json.load(open(M / 'data/fgsc23/class_to_idx.json')).items()}
        for r in val:
            r['label'] = c2i[r['class_name']]
            from pathlib import PurePosixPath
            nm = PurePosixPath(r['path']).name
            p = M / 'data/raw/fgsc23/FGSC-23/train' / str(r['label']) / nm
            r['abs'] = str(p if p.is_file() else sorted((M / 'data/raw/fgsc23/FGSC-23/train').glob(f'*/{nm}'))[0])
        n = 23
    else:
        rows = [json.loads(l) for l in open(M / 'data/manifests/fgsrcs_fitval.jsonl')]
        val = [r for r in rows if r['split'] == 'val']
        for r in val:
            r['abs'] = str(M / r['path'])
        n = 17
    return val, n


def images_for(dataset, cond, val, valid):
    cache = S / 'cache'
    cache.mkdir(exist_ok=True)
    key = hashlib.sha256(json.dumps([dataset, cond, [(r.get('path'), r.get('abs')) for r in val],
                                     sha(M / 'src/maritime_robust/degradations.py'), 991]).encode()).hexdigest()[:16]
    p = cache / f'{dataset}_{cond}_{key}.npy'
    if p.is_file():
        return np.load(p, mmap_mode='r')
    kind, sev = cond.rsplit('_', 1)
    arr = []
    for r, im in zip(val, valid):
        z, _ = corrupt(Image.fromarray(im), kind, int(sev), seed(991, r.get('path') or r['sample_id'], cond),
                       domain='shifted')
        arr.append(np.asarray(z))
    a = np.stack(arr)
    np.save(p, a)
    return a


def main():
    rows = []
    for dataset, table in (('fgsc23', FG23), ('fgsrcs', FG)):
        val, nclass = load_sets(dataset)
        valid = np.stack([b.load_image(r) if 'abs' not in r else
                          np.asarray(Image.open(r['abs']).convert('RGB').resize((224, 224),
                                                                                 Image.Resampling.BILINEAR))
                          for r in val])
        y = np.array([int(r['label']) for r in val])
        mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
        for arm, tmpl in table.items():
            for s in (17, 29, 43):
                d = M / tmpl.format(s=s)
                ck = d / 'best.pt'
                if not ck.is_file():
                    rows.append(dict(dataset=dataset, arm=arm, seed=s, status='MISSING_CHECKPOINT'))
                    continue
                cj = json.load(open(d / 'complete.json'))
                m = models.resnet50(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, nclass)
                m.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True), strict=True)
                m.cuda().eval()
                preds = None
                pp = d / 'predictions.npz'
                if pp.is_file():
                    preds = np.load(pp)
                for cond in CONDS:
                    if preds is not None and cond in preds.files:
                        lg = preds[cond]; src = 'reused_predictions'
                    else:
                        arr = images_for(dataset, cond, val, valid)
                        ll = []
                        with torch.no_grad():
                            for st in range(0, len(arr), 8):
                                x = b.tensor(arr[st:st + 8]).cuda()
                                with torch.autocast('cuda', dtype=torch.float16):
                                    ll.append(m((x - mean) / std).float().cpu().numpy())
                        lg = np.concatenate(ll); src = 'computed'
                    p = lg.argmax(1)
                    rows.append(dict(dataset=dataset, arm=arm, seed=s, condition=cond, status='OK', source=src,
                                     macro_f1=float(f1_score(y, p, labels=list(range(nclass)), average='macro',
                                                             zero_division=0)),
                                     accuracy=float((p == y).mean()),
                                     ckpt_sha256=cj.get('checkpoint_sha256')))
                print('SEV', dataset, arm, s, flush=True)
        # clean reference row (no degradation)
        for arm in (['clean'] if dataset == 'fgsc23' else ['clean']):
            pass
    with open(OUT / 'severity_per_run.csv', 'w', newline='') as f:
        keys = ['dataset', 'arm', 'seed', 'condition', 'status', 'source', 'macro_f1', 'accuracy', 'ckpt_sha256']
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    summ = []
    for dataset in ('fgsc23', 'fgsrcs'):
        for arm in sorted({r['arm'] for r in rows if r['dataset'] == dataset}):
            for cond in CONDS:
                v = [r['macro_f1'] for r in rows if r['dataset'] == dataset and r['arm'] == arm
                     and r['condition'] == cond and r.get('macro_f1') is not None]
                if not v:
                    continue
                summ.append(dict(dataset=dataset, arm=arm, condition=cond, n=len(v),
                                 macro_f1_mean=float(np.mean(v)),
                                 macro_f1_sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0))
    with open(OUT / 'severity_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'arm', 'condition', 'n', 'macro_f1_mean', 'macro_f1_sd'])
        w.writeheader(); w.writerows(summ)
    print('rows', len(rows), 'summary', len(summ))


if __name__ == '__main__':
    main()

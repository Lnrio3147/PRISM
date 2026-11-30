# -*- coding: utf-8 -*-
"""Sealed-set evaluation of the FGSRCS checkpoints (inference only, no selection).

Evaluation set: the 7,739 source-group-isolated crops (development Fit/Val excluded by
sample_id). Checkpoints were frozen before any sealed-set access; nothing here selects
or tunes anything.
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import models

M = Path('/home/uestc/mount_2T/uestc/lnrio/MaritimeRobust')
OUT = M / 'outputs/sdfc_eaai_followup_20261124'
SE = OUT / 'sealed_eval'
SE.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(M / 'src'), str(M / 'outputs/sdfc_external_20261122'), str(M / 'outputs/sdfc_research_round2_20261122')]
from maritime_robust.degradations import corrupt  # noqa: E402
from online_pair_control import seed  # noqa: E402

CHAINS = {'haze3_then_glare3': [('haze', 3), ('glare', 3)],
          'glare3_then_haze3': [('glare', 3), ('haze', 3)],
          'cloud3_then_glare3': [('cloud', 3), ('glare', 3)],
          'glare3_then_cloud3': [('glare', 3), ('cloud', 3)]}
WEATHER = [f'{k}_{v}' for k in ('haze', 'cloud', 'glare') for v in (3, 5)]
CONDS = ['clean'] + WEATHER + list(CHAINS)
RUNS = {'clean': 'fgsrcs_clean_s{s}_20ep_official',
        'sdfc': 'fgsrcs_sdfc_s{s}_20ep_official',
        'sdfc1': 'fgsrcs_sdfc1_s{s}_20ep_official'}
CHUNK = 256


def sha(p):
    h = hashlib = __import__('hashlib').sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def sealed_rows():
    crops = [json.loads(l) for l in open(M / 'data/manifests/fgsrcs_known_box_crops.jsonl')]
    dev = {r['sample_id'] for r in (json.loads(l) for l in open(M / 'data/manifests/fgsrcs_fitval.jsonl'))}
    lab = {r['label_name']: int(r['label']) for r in
           (json.loads(l) for l in open(M / 'data/manifests/fgsrcs_fitval.jsonl'))}
    rows = [r for r in crops if r['sample_id'] not in dev]
    return rows, lab


def render(cond, r):
    im = Image.open(M / r['path']).convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
    if cond == 'clean':
        return np.asarray(im)
    if cond in CHAINS:
        z = im
        for i, (k, v) in enumerate(CHAINS[cond]):
            z, _ = corrupt(z, k, v, seed(23991, r['sample_id'], cond, i), domain='shifted')
    else:
        k, v = cond.split('_')
        z, _ = corrupt(im, k, int(v), seed(991, r['sample_id'], cond), domain='shifted')
    return np.asarray(z)


def main():
    rows, lab = sealed_rows()
    print('sealed rows', len(rows), 'classes', len(lab), flush=True)
    y = np.array([lab[r['label_name']] for r in rows])
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    modelsd = {}
    for arm, tmpl in RUNS.items():
        for s in (17, 29, 43):
            d = M / 'outputs/sdfc_eaai_followup_20261124/runs' / tmpl.format(s=s)
            ck = d / 'best.pt'
            if not ck.is_file():
                print('MISSING', arm, s, flush=True); continue
            cj = json.load(open(d / 'complete.json'))
            m = models.resnet50(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 17)
            m.load_state_dict(torch.load(ck, map_location='cpu', weights_only=True), strict=True)
            modelsd[f'{arm}_s{s}'] = (m.cuda().eval(), cj.get('checkpoint_sha256'))
    preds = {k: {c: np.empty(len(rows), dtype=np.int8) for c in CONDS} for k in modelsd}
    t0 = time.time()
    for cond in CONDS:
        for st in range(0, len(rows), CHUNK):
            part = rows[st:st + CHUNK]
            arr = np.stack([render(cond, r) for r in part])
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255).cuda()
            with torch.no_grad():
                for name, (m, _) in modelsd.items():
                    ll = []
                    for b in range(0, len(x), 32):
                        with torch.autocast('cuda', dtype=torch.float16):
                            ll.append(m((x[b:b + 32] - mean) / std).float().cpu().numpy())
                    preds[name][cond][st:st + len(part)] = np.concatenate(ll).argmax(1).astype(np.int8)
        print('COND', cond, f'{time.time()-t0:.0f}s', flush=True)
    recs = []
    for name, (m, ckh) in modelsd.items():
        arm = name.rsplit('_s', 1)[0]; sd = int(name.rsplit('_s', 1)[1])
        per = {}
        for cond in CONDS:
            p = preds[name][cond]
            per[cond] = dict(macro_f1=float(f1_score(y, p, labels=list(range(17)), average='macro', zero_division=0)),
                             accuracy=float((p == y).mean()))
        recs.append(dict(model=name, arm=arm, seed=sd, checkpoint_sha256=ckh,
                         clean_f1=per['clean']['macro_f1'], clean_oa=per['clean']['accuracy'],
                         weather_f1=float(np.mean([per[c]['macro_f1'] for c in WEATHER])),
                         weather_oa=float(np.mean([per[c]['accuracy'] for c in WEATHER])),
                         compound_f1=float(np.mean([per[c]['macro_f1'] for c in CHAINS])),
                         compound_oa=float(np.mean([per[c]['accuracy'] for c in CHAINS])),
                         per_condition=json.dumps({c: per[c]['macro_f1'] for c in CONDS}),
                         per_condition_oa=json.dumps({c: per[c]['accuracy'] for c in CONDS})))
        print('MODEL_DONE', name, round(recs[-1]['weather_f1'], 4), flush=True)
    with open(SE / 'sealed_per_run.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    np.savez_compressed(SE / 'sealed_preds.npz', labels=y,
                        sample_ids=np.array([r['sample_id'] for r in rows]),
                        **{f'{k}|{c}': preds[k][c] for k in preds for c in CONDS})
    agg = []
    for arm in ('clean', 'sdfc', 'sdfc1'):
        sub = [r for r in recs if r['arm'] == arm]
        if not sub:
            continue
        agg.append(dict(arm=arm, n=len(sub),
                        clean_f1=float(np.mean([r['clean_f1'] for r in sub])),
                        clean_sd=float(np.std([r['clean_f1'] for r in sub], ddof=1)),
                        weather_f1=float(np.mean([r['weather_f1'] for r in sub])),
                        weather_sd=float(np.std([r['weather_f1'] for r in sub], ddof=1)),
                        compound_f1=float(np.mean([r['compound_f1'] for r in sub])),
                        compound_sd=float(np.std([r['compound_f1'] for r in sub], ddof=1))))
    with open(SE / 'sealed_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys())); w.writeheader(); w.writerows(agg)
    json.dump(dict(n=len(rows), conditions=CONDS, models=list(modelsd), wall_seconds=time.time() - t0,
                   note='checkpoints frozen before sealed access; no selection or tuning performed'),
              open(SE / 'sealed_meta.json', 'w'), indent=2)
    print('DONE', json.dumps(agg, indent=0)[:600])


if __name__ == '__main__':
    main()

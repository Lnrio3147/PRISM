"""Protocol invariants for the corrected CIFAR experiment (v2)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from maritime_robust.cifar_v2 import (FORMAL_SAMPLES, ROLES, decide, expected_condition_keys,
                                      load_completed_eval, load_split, main_metric, psnr_image,
                                      select_m, sha256_file, verify_batch_freeze, verify_freeze)

PROJECT = Path(__file__).resolve().parents[1]
SPLIT = PROJECT / "artifacts/cifar_v2/split.json"


def load_script(name):
    path = PROJECT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_roles_deterministic_and_disjoint():
    split = load_script("cifar_split")
    targets = np.repeat(np.arange(10), 60)
    counts = {"fit": 40, "selection": 10, "calibration": 5, "target": 5}
    a = split.make_roles(targets, counts)
    b = split.make_roles(targets, counts)
    seen = np.concatenate([a[r] for r in ROLES])
    assert len(seen) == len(np.unique(seen))
    for role in ROLES:
        assert np.array_equal(a[role], b[role])
        assert len(a[role]) == counts[role] * 10


def test_real_split_roles_disjoint_by_hash():
    if not SPLIT.exists():
        pytest.skip("protocol split not generated yet")
    roles, payload = load_split(SPLIT)
    hashes = payload["pixel_sha256"]
    seen = set()
    for role in ROLES:
        role_hashes = {hashes[str(int(i))] for i in roles[role]}
        assert not (seen & role_hashes), f"{role} shares pixels with another role"
        seen |= role_hashes


def test_psnr_is_per_image():
    clean = np.zeros((4, 4, 3), dtype=np.float32)
    pred = np.full_like(clean, 0.1)
    expected = 10 * np.log10(1.0 / 0.01)
    assert psnr_image(pred, clean) == pytest.approx(expected, rel=1e-6)
    assert psnr_image(clean, clean) == float("inf")


def test_select_m_tie_prefers_smaller_m():
    rows = [{"m": 3, "psnr_mean": 21.0}, {"m": 1, "psnr_mean": 19.0},
            {"m": 2, "psnr_mean": 23.0}, {"m": 4, "psnr_mean": 25.0}]
    # reference 22.0: |21-22| = |23-22| -> smaller m (2) wins
    for row in rows:
        row["reference"] = 22.0
    assert select_m(rows)["m"] == 2


def test_main_metric_uses_only_pairs():
    accuracy = {"clean": 0.9, "fog_1": 0.5, "fog+snow_3": 0.2, "snow+fog_3": 0.4}
    assert main_metric(accuracy) == pytest.approx(0.3)


def test_decide_two_seed_preliminary_and_double_negative():
    positive = {17: {"ncf": 0.70, "augmix": 0.67}, 29: {"ncf": 0.69, "augmix": 0.68}}
    out = decide(positive)
    assert out["state"] == "preliminary"
    assert "初步复现通过" in out["verdict"]

    negative = {17: {"ncf": 0.66, "augmix": 0.68}, 29: {"ncf": 0.67, "augmix": 0.68}}
    out = decide(negative)
    assert out["state"] == "stopped"
    assert len(out["diffs_pp"]) == 2


def test_decide_mixed_requires_expansion_then_four_seed_rule():
    mixed = {17: {"ncf": 0.70, "augmix": 0.67}, 29: {"ncf": 0.66, "augmix": 0.68}}
    out = decide(mixed)
    assert out["state"] == "needs_expansion"

    four = {17: {"ncf": 0.70, "augmix": 0.67}, 29: {"ncf": 0.66, "augmix": 0.68},
            43: {"ncf": 0.70, "augmix": 0.68}, 59: {"ncf": 0.70, "augmix": 0.68}}
    out = decide(four)
    assert out["completed_seeds"] == [17, 29, 43, 59]
    # diffs +3, -2, +2, +2: mean +1.25 < 1.5 -> not established
    assert out["state"] == "expanded"
    assert "不成立" in out["verdict"]

    four[29] = {"ncf": 0.69, "augmix": 0.68}       # diffs +3, +1, +2, +2 -> mean +2
    out = decide(four)
    assert out["state"] == "four_seed"
    assert "成立" in out["verdict"]


def test_verify_freeze_rejects_tampered_bank(tmp_path):
    split = tmp_path / "split.json"
    estimator = tmp_path / "estimator.pt"
    bank = tmp_path / "bank.npz"
    calibration = tmp_path / "calibration.json"
    run = tmp_path / "run"
    run.mkdir()
    for path in (split, estimator, bank, calibration):
        path.write_bytes(b"x")
    calibration.write_text(json.dumps({"selected_m": 2}))
    settings = {"aug": "ncf", "field_repeats": 2, "field_compound": True,
                "field_bank": str(bank), "split_file": str(split)}
    (run / "complete.json").write_text(json.dumps(settings))
    config = {
        "frozen": True,
        "split": {"file": str(split)},
        "estimator": {"ckpt": str(estimator)},
        "bank": {"file": str(bank)},
        "calibration": {"file": str(calibration), "selected_m": 2},
        "hashes": {"split_sha256": sha256_file(split),
                   "estimator_sha256": sha256_file(estimator),
                   "bank_sha256": sha256_file(bank),
                   "calibration_sha256": sha256_file(calibration)},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    assert verify_freeze(config_path, run)["frozen"]

    bank.write_bytes(b"tampered")
    with pytest.raises(SystemExit, match="bank_sha256 mismatch"):
        verify_freeze(config_path, run)


def build_batch(tmp_path, seeds=(17, 29)):
    """Six completed runs plus a matching batch-freeze manifest."""
    config = {
        "frozen": True,
        "evaluation": {"formal": True},
        "decision": {"first_stage_seeds": list(seeds)},
        "classifier": {"arch": "resnet18", "stem": "cifar", "epochs": 1, "batch_size": 32,
                       "optimizer": {"name": "sgd", "lr": 0.1, "momentum": 0.9,
                                     "weight_decay": 0.0005, "nesterov": True}},
        "calibration": {"selected_m": 2},
        "bank": {"file": "artifacts/bank.npz"},
        "hashes": {"split_sha256": "s", "estimator_sha256": "e",
                   "bank_sha256": "b", "calibration_sha256": "c"},
    }
    config_path = tmp_path / "configs" / "config.json"
    config_path.parent.mkdir()
    config_path.write_text(json.dumps(config))
    arms = {"standard": "clean", "augmix": "augmix", "ncf": "ncf"}
    runs = []
    for arm, aug in arms.items():
        for seed in seeds:
            tag = f"{arm}_s{seed}"
            run = tmp_path / "runs" / tag
            run.mkdir(parents=True)
            settings = {"aug": aug, "seed": seed, "arch": "resnet18", "stem": "cifar",
                        "epochs": 1, "batch_size": 32, "optimizer": config["classifier"]["optimizer"],
                        "split_sha256": "s", "field_repeats": 2, "field_compound": True,
                        "field_bank": "artifacts/bank.npz"}
            (run / "best.pt").write_bytes(f"ckpt-{tag}".encode())
            (run / "history.json").write_text("[]")
            (run / "complete.json").write_text(json.dumps(settings))
            runs.append({"arm": arm, "seed": seed, "run_dir": f"runs/{tag}",
                         "checkpoint_sha256": sha256_file(run / "best.pt"),
                         "complete_sha256": sha256_file(run / "complete.json"),
                         "history_sha256": sha256_file(run / "history.json")})
    manifest = {"complete": True, "seeds": list(seeds), "arms": list(arms),
                "protocol_hashes": config["hashes"], "runs": runs}
    manifest_path = tmp_path / "batch.json"
    manifest_path.write_text(json.dumps(manifest))
    return config_path, manifest_path, manifest, runs


def test_batch_freeze_requires_all_six(tmp_path):
    config_path, manifest_path, manifest, runs = build_batch(tmp_path)
    assert len(verify_batch_freeze(config_path, manifest_path)["runs"]) == 6
    manifest["runs"] = runs[:-1]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="batch incomplete"):
        verify_batch_freeze(config_path, manifest_path)


def test_batch_freeze_rejects_replaced_checkpoint(tmp_path):
    config_path, manifest_path, _, runs = build_batch(tmp_path)
    (tmp_path / runs[0]["run_dir"] / "best.pt").write_bytes(b"swapped")
    with pytest.raises(SystemExit, match="hash differs"):
        verify_batch_freeze(config_path, manifest_path)


def test_batch_freeze_rejects_settings_drift(tmp_path):
    config_path, manifest_path, _, runs = build_batch(tmp_path)
    run = tmp_path / runs[0]["run_dir"]
    settings = json.loads((run / "complete.json").read_text())
    settings["epochs"] = 2
    (run / "complete.json").write_text(json.dumps(settings))
    manifest = json.loads(manifest_path.read_text())
    for entry in manifest["runs"]:
        if entry["arm"] == runs[0]["arm"] and entry["seed"] == runs[0]["seed"]:
            entry["complete_sha256"] = sha256_file(run / "complete.json")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="settings differ"):
        verify_batch_freeze(config_path, manifest_path)


def test_augmix_loss_official_uses_clean_ce():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    oc, o1, o2 = (torch.randn(8, 10) for _ in range(3))
    y = torch.randint(0, 10, (8,))
    train = load_script("cifar_train")

    pc, p1, p2 = (torch.softmax(t, 1) for t in (oc, o1, o2))
    pm = (pc + p1 + p2) / 3

    def kl(p, q):
        return (p * (p.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(1).mean()

    jsd = (kl(pc, pm) + kl(p1, pm) + kl(p2, pm)) / 3
    official = train.augmix_loss(oc, o1, o2, y, official=True)
    variant = train.augmix_loss(oc, o1, o2, y, official=False)
    assert official.item() == pytest.approx(F.cross_entropy(oc, y).item() + 12 * jsd.item(), rel=1e-6)
    assert variant.item() == pytest.approx(
        ((F.cross_entropy(o1, y) + F.cross_entropy(o2, y)) / 2).item() + 12 * jsd.item(), rel=1e-6)

    # Identical views: the JSD term vanishes in both recipes.
    degenerate = train.augmix_loss(oc, oc, oc, y, official=True)
    assert degenerate.item() == pytest.approx(F.cross_entropy(oc, y).item(), rel=1e-6)


def test_batch_freeze_accepts_declared_arm_subset(tmp_path):
    config_path, manifest_path, manifest, runs = build_batch(tmp_path)
    only_ncf = [r for r in runs if r["arm"] == "ncf"]
    manifest["arms"] = ["ncf"]
    manifest["runs"] = only_ncf
    manifest_path.write_text(json.dumps(manifest))
    out = verify_batch_freeze(config_path, manifest_path)
    assert {(r["arm"], r["seed"]) for r in out["runs"]} == {("ncf", 17), ("ncf", 29)}


def test_batch_freeze_accepts_predeclared_expansion(tmp_path):
    config_path, manifest_path, _, runs = build_batch(tmp_path, seeds=(17, 29, 43, 59))
    config = json.loads(config_path.read_text())
    config["decision"]["first_stage_seeds"] = [17, 29]
    config["decision"].pop("expansion_seeds", None)
    config["classifier"]["expansion_seeds"] = [43, 59]
    config_path.write_text(json.dumps(config))
    manifest = json.loads(manifest_path.read_text())
    manifest["protocol_hashes"] = config["hashes"]
    manifest_path.write_text(json.dumps(manifest))
    out = verify_batch_freeze(config_path, manifest_path)
    assert len(out["runs"]) == 12

    bad = json.loads(manifest_path.read_text())
    bad["seeds"] = [17, 29, 43]
    bad["runs"] = [r for r in bad["runs"] if r["seed"] != 59]
    manifest_path.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="neither the first stage"):
        verify_batch_freeze(config_path, manifest_path)


def test_partial_eval_is_rejected(tmp_path):
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "summary.json").write_text(json.dumps({"accuracy": {"clean": 0.9}}))
    with pytest.raises(SystemExit, match="no eval_complete.json"):
        load_completed_eval(eval_dir, formal=True)

    subset = ["clean", "fog_1"]
    (eval_dir / "eval_complete.json").write_text(json.dumps(
        {"complete": True, "keys": subset, "n": FORMAL_SAMPLES}))
    with pytest.raises(SystemExit, match="condition keys"):
        load_completed_eval(eval_dir, formal=True)

    full = sorted(expected_condition_keys())
    (eval_dir / "eval_complete.json").write_text(json.dumps(
        {"complete": True, "keys": full, "n": FORMAL_SAMPLES}))
    with pytest.raises(SystemExit, match="summary keys differ"):
        load_completed_eval(eval_dir, formal=True)

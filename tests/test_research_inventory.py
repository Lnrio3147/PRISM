"""Prevent partial or mismatched experiments from being reported as full-grid results."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "research_inventory", Path(__file__).resolve().parents[1] / "scripts/research_inventory.py")
inventory = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inventory)


def full_grid():
    return {"arch": "resnet18", "n": 10000, "conditions": 601,
            "accuracy": {k: 0.8 for k in inventory.EXPECTED_KEYS}}


def test_expected_grid_matches_actual_corruption_protocol():
    from maritime_robust.external import cifar_c

    expected = {"clean"}
    expected.update(f"{f}_{s}" for f in cifar_c.NAMES for s in cifar_c.SEVERITIES)
    expected.update(f"{a}+{b}_{s}" for a, b in cifar_c.all_pairs()
                    for s in cifar_c.SEVERITIES)
    assert inventory.EXPECTED_KEYS == expected
    assert inventory.HELD_PAIRS == {frozenset(p) for p in cifar_c.HELD_OUT}


@pytest.mark.parametrize("change", ["partial", "wrong_key", "small_test", "nan"])
def test_full_grid_gate_rejects_incomparable_summaries(change):
    data = full_grid()
    if change == "partial":
        data["accuracy"].pop("clean")
        data["conditions"] = 600
    elif change == "wrong_key":
        data["accuracy"]["fake_1"] = data["accuracy"].pop("clean")
    elif change == "small_test":
        data["n"] = 100
    else:
        data["accuracy"]["clean"] = float("nan")
    assert inventory.grid_status(data)[0] != "complete"


def test_partial_run_never_enters_metrics_even_if_training_is_complete(tmp_path):
    run = inventory.PREFIX + "ncf_c_ab_r2_s29"
    directory = tmp_path / "reports/cifar_grid" / run
    directory.mkdir(parents=True)
    data = full_grid()
    data["accuracy"] = {k: v for k, v in data["accuracy"].items() if "+" not in k}
    data["conditions"] = len(data["accuracy"])
    (directory / "summary.json").write_text(json.dumps(data))
    training = tmp_path / "runs_cifar" / run
    training.mkdir(parents=True)
    (training / "config.json").write_text(json.dumps({"seed": 29}))
    (training / "complete.json").write_text(json.dumps({"training_wall_seconds": 5}))
    row, = inventory.collect_cifar(tmp_path)
    assert row["training_complete"]
    assert row["grid_status"] == "partial"
    assert row["metrics_pct"] is None
    assert not row["table_eligible"]
    rendered = inventory.render_results([row])
    main_table = rendered.split("## 2.")[0]
    assert run not in main_table
    assert "76/601" in rendered


def test_contrast_requires_same_seed_and_training_recipe():
    a = {"table_eligible": True, "seed": 17,
         "config": {"dataset": "cifar10", "arch": "resnet18", "stem": "cifar",
                    "epochs": 200, "batch_size": 128, "optimizer": {"lr": 0.1},
                    "corrupt_probability": 0.5, "severity": 3}}
    b = copy.deepcopy(a)
    assert inventory.comparable(a, b)
    b["seed"] = 29
    assert not inventory.comparable(a, b)
    b["seed"] = 17
    b["config"]["stem"] = "torchvision"
    assert not inventory.comparable(a, b)


def test_training_without_evaluation_is_still_indexed(tmp_path):
    run = inventory.PREFIX + "ncf_c_b_s17"
    training = tmp_path / "runs_cifar" / run
    training.mkdir(parents=True)
    (training / "config.json").write_text(json.dumps({"seed": 17, "arch": "resnet18"}))
    row, = inventory.collect_cifar(tmp_path)
    assert row["grid_status"] == "not_evaluated"
    assert row["conditions"] == 0
    assert row["metrics_pct"] is None
    assert not row["table_eligible"]
    assert (tmp_path / row["source"]).exists()

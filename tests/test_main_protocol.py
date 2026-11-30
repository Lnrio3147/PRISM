"""Data isolation, held-out compositions and error bookkeeping for new training."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from maritime_robust.main_protocol import (apply_components, assert_isolated,
    error_decomposition, evaluation_conditions, partition_rows)


@pytest.fixture
def config():
    return json.loads((Path(__file__).resolve().parents[1] / "configs/maritime_main_v2.json").read_text())


def test_split_never_reuses_identities_or_original_test(config):
    rows = [{"sample_id": f"id{i}", "source_group_id": f"group{i}",
             "sha256": f"sha{i}", "pixel_sha256": f"pixel{i}", "label": i % 2,
             "split": "train"} for i in range(40)]
    rows += [{"sample_id": "val", "source_group_id": "val_group", "split": "val", "label": 0},
             {"sample_id": "test", "source_group_id": "test_group", "split": "test", "label": 0}]
    parts = partition_rows(rows, config)
    assert parts == partition_rows(list(reversed(rows)), config)
    assert set(r["sample_id"] for rr in parts.values() for r in rr) == {r["sample_id"] for r in rows if r["split"] != "test"}
    assert_isolated(parts)
    for key in ("sample_id", "source_group_id", "sha256", "pixel_sha256"):
        broken = {"fit": [{key: "same"}], "evaluation": [{key: "same"}]}
        with pytest.raises(ValueError, match=key):
            assert_isolated(broken)


def test_held_conditions_have_all_marginals_and_no_explicit_training_exposure(config):
    conditions = evaluation_conditions(config)
    keys = {c["key"] for c in conditions}
    assert len(keys) == len(conditions) == 41
    assert frozenset(config["held_pair"]) not in {frozenset(p) for p in config["training_pairs"]}
    assert config["held_family"] not in config["weather_families"]
    for c in conditions:
        if len(c["components"]) == 2:
            for family in c["components"]:
                assert f"{family}_{c['severity']}" in keys


def test_constituent_draw_replay_and_phase_isolation(config):
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (64, 64, 3), dtype=np.uint8))
    direct = apply_components(image, ["haze", "glare"], 5, "image", "evaluation", config)
    intermediate = apply_components(image, ["haze"], 5, "image", "evaluation", config)
    replay = apply_components(intermediate, ["glare"], 5, "image", "evaluation", config)
    assert np.array_equal(direct, replay)
    target = apply_components(image, ["haze", "glare"], 5, "image", "target", config)
    assert not np.array_equal(direct, target)


def test_union_residual_subtracts_recovered_errors():
    a = np.array([True, True, False, True])
    b = np.array([True, True, True, False])
    ab = np.array([False, True, True, False])
    result = error_decomposition(ab, a, b)
    assert result["new_error"] == .25
    assert result["recovered_error"] == .25
    assert result["union_excess"] == 0

"""Contract tests for the ship inference interface (delivery phase)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from maritime_robust import ship_inference as S  # noqa: E402

CKPT = S.DEFAULT_CHECKPOINT
needs_ckpt = pytest.mark.skipif(not CKPT.is_file(), reason="frozen T0 checkpoint not present")


def manifest_image(split="fit", index=0) -> Path:
    rows = [r for r in csv.DictReader(
        (PROJECT / "data/fgsc23/split_manifest.csv").open()) if r["split"] == split]
    return PROJECT / rows[index]["path"]


def test_class_map_is_complete_and_contiguous():
    mapping = S.load_class_map()
    assert len(mapping) == 23
    assert mapping[0] == "non-ship"


def test_missing_artifacts_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.ShipClassifier(tmp_path / "absent.pt")
    with pytest.raises(FileNotFoundError):
        S.load_class_map(tmp_path / "absent.json")


def test_class_map_must_be_contiguous(tmp_path):
    path = tmp_path / "classes.json"
    path.write_text(json.dumps({"0": "a", "1": "b", "3": "d"}))
    with pytest.raises(ValueError):
        S.load_class_map(path)


@needs_ckpt
def test_class_map_length_must_match_checkpoint(tmp_path):
    path = tmp_path / "classes.json"
    path.write_text(json.dumps({str(i): f"c{i}" for i in range(3)}))
    with pytest.raises(ValueError):
        S.ShipClassifier(CKPT, class_map=path)


@needs_ckpt
def test_sha_mismatch_rejected():
    with pytest.raises(ValueError):
        S.ShipClassifier(CKPT, expect_sha256="0" * 64)


@needs_ckpt
def test_single_image_prediction_contract():
    clf = S.ShipClassifier(CKPT, device="cpu")
    rec = clf.predict(manifest_image(), top_k=5)
    assert rec["checkpoint_sha256"] == S.sha256_file(CKPT)
    assert rec["predicted_class_id"] == rec["top_k"][0]["class_id"]
    assert rec["predicted_class_name"] == clf.class_map[rec["predicted_class_id"]]
    assert len(rec["top_k"]) == 5
    probs = [t["probability"] for t in rec["top_k"]]
    assert probs == sorted(probs, reverse=True)
    assert abs(sum(t["probability"] for t in clf.predict(manifest_image(), top_k=23)["top_k"]) - 1.0) < 1e-4
    assert all(0 <= t["class_id"] < 23 for t in rec["top_k"])


@needs_ckpt
def test_batch_and_machine_readable_outputs(tmp_path):
    clf = S.ShipClassifier(CKPT, device="cpu")
    images = [manifest_image("fit", 0), manifest_image("fit", 1)]
    recs = clf.predict_many(images, top_k=3)
    assert [r["predicted_class_id"] for r in recs] == [
        r["top_k"][0]["class_id"] for r in recs]
    json_path, csv_path = tmp_path / "pred.json", tmp_path / "pred.csv"
    S.write_json(recs, json_path)
    S.write_csv([{**r, "image": str(p)} for r, p in zip(recs, images)], csv_path, top_k=3)
    assert json.loads(json_path.read_text())[0]["predicted_class_name"]
    rows = list(csv.DictReader(csv_path.open()))
    assert len(rows) == 2 and rows[0]["top1_name"]

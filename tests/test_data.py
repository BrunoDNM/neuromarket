import hashlib
import json

import pandas as pd
import pytest

from neuromarket.data.igt import ingest, parse_trials


def source(tmp_path):
    path = tmp_path / "raw/s-01/IGT.csv"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"iteration": range(1, 201), "EEG sample": range(200),
                  "decision": "B", "win": 100, "lose": -150,
                  "balance": [2000 - 50 * t for t in range(1, 201)]}).to_csv(path, index=False)
    return path


def test_signed_outcomes_and_task_boundaries(tmp_path):
    frame, missing, errors = parse_trials(source(tmp_path), "s-01")
    assert errors == []
    assert not any(missing.values())
    assert frame.loc[0, ["gain", "loss", "net", "balance"]].tolist() == [100, 150, -50, 1950]
    assert frame.loc[[99, 100], "session"].tolist() == [1, 2]
    assert frame.loc[[99, 100], "block"].tolist() == [5, 6]


@pytest.mark.parametrize("column,new,issue", [
    ("iteration", 8, "trial numbers"), ("balance", 0, "balance does not reconcile"),
    ("decision", "", "deck choice"), ("lose", 5, "wrong sign"),
])
def test_corrupt_sequence_is_excluded(tmp_path, column, new, issue):
    path = source(tmp_path)
    rows = pd.read_csv(path)
    rows.loc[0, column] = new
    rows.to_csv(path, index=False)
    frame, _, errors = parse_trials(path, "s-01")
    assert frame is None
    assert any(issue in reason for reason in errors)


def test_ingestion_checks_publisher_hash_and_preserves_bytes(tmp_path):
    path = source(tmp_path)
    original = path.read_bytes()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"doi": "test", "license": "test",
                                    "files": {"s-01/IGT.csv": {"sha256": hashlib.sha256(original).hexdigest()}}}))
    raw = path.parents[1]
    audit = ingest(raw, manifest, tmp_path / "out")
    assert audit["trials_included"] == 200
    assert path.read_bytes() == original
    path.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        ingest(raw, manifest, tmp_path / "out")

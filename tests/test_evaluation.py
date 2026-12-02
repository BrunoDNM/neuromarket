import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neuromarket.evaluation.metrics import trial_predictions
from neuromarket.experiments.robustness import deck_schedule
from neuromarket.experiments.run import split_groups
from neuromarket.models.choice import Sequences


def test_nested_roles_keep_outer_test_participants_out():
    ids = np.arange(59)
    rng = np.random.default_rng(173)
    visited = []
    for train, test in split_groups(ids, 5, rng):
        assert not set(train).intersection(test)
        visited.extend(test)
        valid = []
        for train_inner, test_inner in split_groups(train, 3, rng):
            assert not set(train_inner).intersection(test_inner)
            assert not set(test).intersection(train_inner)
            assert not set(test).intersection(test_inner)
            valid.extend(test_inner)
        assert sorted(valid) == list(train)
    assert sorted(visited) == list(ids)


def test_trial_scores_and_calibration_prefix_metric():
    a = np.array([[0, 1, 1]], dtype=np.uint8)
    data = Sequences(a, np.zeros(a.shape), np.zeros(a.shape))
    p = np.array([[[0.25] * 4, [0.1, 0.7, 0.1, 0.1], [0.25] * 4]])
    scores = trial_predictions(["x"], data, p, seed=1, fold=2, setting="calibration", model="test", skip=1)
    assert scores["trial"].tolist() == [2, 3]
    np.testing.assert_allclose(scores["nll"], -np.log([0.7, 0.25]))
    np.testing.assert_allclose(scores["brier"], [0.12, 0.75])
    np.testing.assert_allclose(scores["accuracy"], [1, 0.25])


def test_forward_payoff_inconsistency_is_detected():
    choices = np.tile(np.repeat(np.arange(4, dtype=np.uint8), 10), (2, 1))
    gains = np.ones_like(choices, dtype=float)
    losses = np.zeros_like(gains)
    assert deck_schedule(Sequences(choices, gains, losses))[2].tolist() == [10] * 4
    losses[1, 0] = 1
    with pytest.raises(ValueError, match="inconsistent"):
        deck_schedule(Sequences(choices, gains, losses))


def test_shipped_predictions_follow_real_split_manifest():
    default = Path(__file__).resolve().parents[1] / "results/primary"
    path = Path(os.environ.get("NEUROMARKET_RUN", default))
    if not all((path / name).is_file() for name in ("run.json", "predictions.csv.gz", "splits.csv")):
        pytest.skip("Run the empirical experiment to verify saved outputs")
    config = json.loads((path / "run.json").read_text())["config"]
    p = pd.read_csv(path / "predictions.csv.gz")
    splits = pd.read_csv(path / "splits.csv")
    outer = splits.query("inner_fold == 0 and role == 'test'")[["seed", "fold", "participant"]]
    assert len(p.merge(outer, validate="many_to_one")) == len(p)
    assert not p.duplicated(["setting", "seed", "model", "participant", "trial"]).any()
    amvl = p.loc[p["model"].eq("AMVL")]
    assert amvl.groupby(["seed", "participant"]).size().eq(config["primary_trials"]).all()
    assert amvl.groupby("seed")["participant"].nunique().eq(59).all()
    for (seed, fold), group in splits.groupby(["seed", "fold"]):
        held_out = set(group.loc[group["role"].eq("test"), "participant"])
        assert not held_out.intersection(group.loc[group["inner_fold"].gt(0), "participant"])
        assert len(held_out) > 0
    assert p.query("setting == 'calibration'")["trial"].min() == config["calibration_trials"] + 1
    assert np.allclose(p[["p_A", "p_B", "p_C", "p_D"]].sum(axis=1), 1)
    for name, digest in json.loads((path / "run.json").read_text())["artifacts"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest

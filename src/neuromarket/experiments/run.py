"""Nested participant-held-out evaluation and saved research outputs."""
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy

from neuromarket.data.igt import DECKS
from neuromarket.evaluation.metrics import SCORES, summarize, trial_predictions
from neuromarket.experiments.robustness import forward_check, recovery
from neuromarket.models.choice import (
    ABLATIONS, AMVL, ESTABLISHED, MODELS, Sequences, adapt, fit, predict,
)


def split_groups(indices, folds, rng):
    """Split unique participant indices and return disjoint train/test roles."""
    if not 2 <= folds <= len(indices) or len(np.unique(indices)) != len(indices):
        raise ValueError("Fold count and unique participant indices are inconsistent")
    for test in np.array_split(rng.permutation(indices), folds):
        yield np.sort(np.setdiff1d(indices, test)), np.sort(test)


def fit_rows(name, seed, fold, stage, result, participant=""):
    rows = []
    for index, value in MODELS[name].free if name in MODELS else ():
        rows.append({"seed": seed, "fold": fold, "stage": stage, "model": name,
                     "participant": participant, "parameter": value.name, "estimate": result.values[index],
                     "lower": value.lower, "upper": value.upper,
                     "boundary": min(abs(result.values[index] - value.lower),
                                     abs(result.values[index] - value.upper)) < 1e-5,
                     "successful": result.successful})
    return rows


def load_data(data_path, config):
    audit = json.loads((data_path / "audit.json").read_text())
    data_file = data_path / "trials.csv"
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != audit["processed_sha256"]:
        raise ValueError("Processed trials differ from the dataset audit. Re-run ingestion.")
    trials = pd.read_csv(data_file)
    first = trials.loc[trials["trial"] <= config["primary_trials"]]
    ids = np.sort(first["participant"].unique())
    shape = (len(ids), config["primary_trials"])
    first = first.sort_values(["participant", "trial"])
    if (not np.array_equal(first["participant"].to_numpy(), np.repeat(ids, shape[1]))
            or not np.array_equal(first["trial"].to_numpy(), np.tile(np.arange(1, shape[1] + 1), len(ids)))):
        raise ValueError("Required primary trial range is incomplete")
    data = Sequences(first["deck"].map(dict(zip(DECKS, range(4), strict=True)))
                     .to_numpy(dtype=np.uint8).reshape(shape),
                     np.ascontiguousarray(first["gain"].to_numpy(dtype=float).reshape(shape) / config["credit_scale"]),
                     np.ascontiguousarray(first["loss"].to_numpy(dtype=float).reshape(shape) / config["credit_scale"]))
    return trials, audit, ids, data


def run(data_path, config_path, output):
    config = json.loads(config_path.read_text())
    length, prefix = config["primary_trials"], config["calibration_trials"]
    if not (1 <= prefix < length <= 100 and length % 20 == 0):
        raise ValueError("Expected whole primary trial blocks and a shorter calibration prefix")
    if not config["split_seeds"] or len(set(config["split_seeds"])) != len(config["split_seeds"]):
        raise ValueError("Expected unique split seeds")
    trials, audit, ids, data = load_data(data_path, config)
    predictions, parameters, splits, selection, optimizer, simulations = [], [], [], [], [], []

    for seed in config["split_seeds"]:
        rng = np.random.default_rng(seed)

        def estimate(name, rows, fold, stage):
            result = fit(name, rows, rng, config["optimizer_starts"], config["optimizer_maxiter"])
            objective = min((item[0] for item in result.starts), default=result.nll)
            for index, (value, success, iterations, status) in enumerate(result.starts):
                optimizer.append({"seed": seed, "fold": fold, "stage": stage, "model": name,
                                  "start": index, "nll": value, "gap_per_trial": (value - objective) / rows.choices.size,
                                  "success": success, "iterations": iterations, "status": status})
            return result

        for fold, (train, test) in enumerate(split_groups(np.arange(len(ids)), config["outer_folds"], rng), 1):
            print(f"Seed {seed} · outer fold {fold}/{config['outer_folds']}", flush=True)
            split_base = {"seed": seed, "fold": fold}
            splits.extend({**split_base, "inner_fold": 0, "participant": ids[i], "role": role}
                          for role, indices in [("train", train), ("test", test)] for i in indices)
            inner_scores = {name: [] for name in ESTABLISHED}
            for inner_fold, (inner_train, inner_valid) in enumerate(
                    split_groups(train, config["inner_folds"], rng), 1):
                splits.extend({**split_base, "inner_fold": inner_fold, "participant": ids[i], "role": role}
                              for role, indices in [("train", inner_train), ("validation", inner_valid)]
                              for i in indices)
                valid = data.subset(inner_valid)
                for name in ESTABLISHED:
                    inner = estimate(name, data.subset(inner_train), fold, f"inner_{inner_fold}")
                    p = predict(name, inner.values, valid)
                    observed = p[*np.indices(valid.choices.shape), valid.choices]
                    inner_scores[name].extend((-np.log(observed).mean(axis=1)).tolist())
            means = {name: float(np.mean(scores)) for name, scores in inner_scores.items()}
            winner = min(means, key=means.get)
            selection.extend({**split_base, "model": name, "inner_nll": score, "selected": name == winner}
                             for name, score in means.items())
            training, testing = data.subset(train), data.subset(test)
            fits = {}
            for name in (*ESTABLISHED, AMVL, *ABLATIONS):
                result = estimate(name, training, fold, "outer")
                fits[name] = result.values
                parameters.extend(fit_rows(name, seed, fold, "outer", result))
                p = predict(name, result.values, testing)
                metadata = {**split_base, "model": name, "setting": "population"}
                table = trial_predictions(ids[test], testing, p, **metadata)
                predictions.append(table)
                if name == winner:
                    predictions.append(table.assign(model="Selected established", selected_model=winner))
                if name == AMVL:
                    metadata.update(setting="calibration", model="AMVL population")
                    predictions.append(trial_predictions(ids[test], testing, p, skip=prefix, **metadata))

            for participant in test:
                single = data.subset([participant])
                fitted = adapt(AMVL, fits[AMVL], data.subset([participant], prefix),
                               config["calibration_penalty"], config["optimizer_maxiter"])
                parameters.extend(fit_rows(AMVL, seed, fold, "prefix", fitted, ids[participant]))
                p = predict(AMVL, fitted.values, single)
                predictions.append(trial_predictions([ids[participant]], single, p, **split_base,
                                                     model="AMVL prefix fit", setting="calibration", skip=prefix))
            if seed == config["split_seeds"][0]:
                sim_rng = np.random.default_rng([config["simulation_seed"], fold])
                simulations.extend(forward_check(config["simulation_draws"], sim_rng, training, testing,
                                                 {AMVL: fits[AMVL], winner: fits[winner]}, fold))

    combined = pd.concat(predictions, ignore_index=True)
    tables = summarize(combined, config, ABLATIONS)
    print("Running synthetic parameter recovery", flush=True)
    agents, parameter_recovery = recovery(config)
    behavior = trials.assign(advantageous=trials["deck"].isin(["C", "D"]))
    behavior_blocks = behavior.groupby(["participant", "session", "block"], as_index=False).agg(
        advantageous=("advantageous", "mean"), mean_net=("net", "mean"), balance=("balance", "last"))
    observed_choices = (behavior.groupby(["session", "block", "deck"]).size().rename("count").reset_index())
    observed_choices["share"] = observed_choices["count"] / observed_choices.groupby("block")["count"].transform("sum")
    model_curves = combined.groupby(["setting", "model", "trial"], as_index=False)[SCORES].mean()
    choice_columns = [f"p_{deck}" for deck in DECKS]
    primary = combined.loc[combined["setting"] == "population"]
    expected_choices = primary.groupby(["model", "block"], as_index=False)[choice_columns].mean()
    tables.update({
        "parameters": pd.DataFrame(parameters), "splits": pd.DataFrame(splits),
        "inner_selection": pd.DataFrame(selection), "optimizer_starts": pd.DataFrame(optimizer),
        "forward_checks": pd.DataFrame(simulations), "synthetic_recovery_agents": agents,
        "synthetic_recovery_summary": parameter_recovery, "behavior_blocks": behavior_blocks,
        "observed_choices": observed_choices, "expected_choices": expected_choices, "learning_curves": model_curves,
    })
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)
        for name, table in tables.items():
            table.to_csv(stage / f"{name}.csv", index=False, float_format="%.10g")
        combined.to_csv(stage / "predictions.csv.gz", index=False, float_format="%.10g",
                        compression={"method": "gzip", "mtime": 0})
        metadata = {
            "result_kind": "empirical", "dataset_audit": audit, "config": config,
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scipy": scipy.__version__, "machine": platform.machine()},
            "artifacts": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(stage.iterdir())},
        }
        (stage / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name in [*metadata["artifacts"], "run.json"]:
            (stage / name).replace(output / name)
    return tables["model_summary"]

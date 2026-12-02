"""Choice scores and participant-paired inference."""
import numpy as np
import pandas as pd

from neuromarket.data.igt import DECKS


P_COLUMNS = tuple(f"p_{deck}" for deck in DECKS)
SCORES = ["nll", "accuracy", "brier"]


def trial_predictions(ids, data, probabilities, *, seed, fold, model, setting, skip=0):
    truth = data.choices[:, skip:].ravel()
    p = probabilities[:, skip:].reshape(-1, 4)
    n, length = data.choices.shape
    trial = np.tile(np.arange(skip + 1, length + 1), n)
    observed = p[np.arange(truth.size), truth]
    prediction = p.argmax(axis=1)
    return pd.DataFrame({
        "seed": seed, "fold": fold, "model": model, "setting": setting,
        "participant": np.repeat(ids, length - skip), "trial": trial, "block": (trial - 1) // 20 + 1,
        "observed": np.array(DECKS)[truth], "predicted": np.array(DECKS)[prediction],
        "confidence": p.max(axis=1),
        "nll": -np.log(observed),
        "accuracy": np.isclose(observed, p.max(axis=1), rtol=0, atol=1e-14)
                    / np.isclose(p, p.max(axis=1)[:, None], rtol=0, atol=1e-14).sum(axis=1),
        "brier": ((p - np.eye(4)[truth]) ** 2).sum(axis=1),
        **dict(zip(P_COLUMNS, p.T, strict=True)),
    })


def summarize(predictions, config, ablations):
    individual = (predictions.groupby(["setting", "seed", "model", "participant"], as_index=False)
                  [SCORES].mean())
    participant = (individual.groupby(["setting", "model", "participant"], as_index=False)
                   [SCORES].mean())
    ids = sorted(participant["participant"].unique())
    rng = np.random.default_rng(config["bootstrap_seed"])
    samples = rng.integers(len(ids), size=(config["bootstrap_draws"], len(ids)))
    signs = rng.choice([-1, 1], size=samples.shape)

    summary = []
    for (setting, model), group in participant.groupby(["setting", "model"]):
        rows = group.set_index("participant").loc[ids]
        result = {"setting": setting, "model": model, "participants": len(rows)}
        for metric in SCORES:
            values = rows[metric].to_numpy()
            low, high = np.quantile(values[samples].mean(axis=1), [0.025, 0.975])
            result.update({metric: values.mean(), f"{metric}_low": low, f"{metric}_high": high})
        summary.append(result)
    score_table = pd.DataFrame(summary)
    score_table["cross_entropy"] = score_table["nll"]

    pairs = []
    contrasts = {"population": [("AMVL", m) for m in
                                ["Selected established", "Frequency", "Previous choice", "Q-learning",
                                 "Sticky Q", "EVL", "PVL-Delta", "PVL-Decay", *ablations]],
                 "calibration": [("AMVL prefix fit", "AMVL population")]}

    for setting, names in contrasts.items():
        wide = participant.loc[participant["setting"] == setting].pivot(
            index="participant", columns="model", values="nll").loc[ids]
        for candidate, reference in names:
            delta = (wide[candidate] - wide[reference]).to_numpy()
            low, high = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
            statistic = abs(delta.mean())
            p_value = (1 + (np.abs((delta * signs).mean(axis=1)) >= statistic).sum()) / (len(signs) + 1)
            pairs.append({
                "setting": setting, "candidate": candidate, "reference": reference,
                "delta_nll": delta.mean(), "low": low, "high": high, "p_sign_flip": p_value,
                "participants_better": int((delta < 0).sum()),
                "primary": setting == "population" and reference == "Selected established",
            })
    paired = pd.DataFrame(pairs)
    exploratory = paired.index[~paired["primary"]]
    ordered = paired.loc[exploratory, "p_sign_flip"].sort_values()
    adjusted = np.minimum(1, np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1)))
    paired.loc[ordered.index, "p_holm_exploratory"] = adjusted

    blocks = (predictions.groupby(["setting", "model", "block", "participant"], as_index=False)[SCORES].mean()
              .groupby(["setting", "model", "block"], as_index=False)[SCORES].mean())
    bins = np.arange(11) / 10
    calibration = []
    for (setting, name), group in predictions.groupby(["setting", "model"]):
        for i, deck in enumerate(DECKS):
            p = group[P_COLUMNS[i]]
            counts = pd.DataFrame({"bin": pd.cut(p, bins, include_lowest=True, labels=False),
                                   "predicted": p, "observed": group["observed"].eq(deck)})
            table = counts.groupby("bin", as_index=False).agg(
                n=("predicted", "size"), predicted=("predicted", "mean"), observed=("observed", "mean"))
            calibration.append(table.assign(deck=deck, model=name, setting=setting))
    return {
        "model_summary": score_table.sort_values(["setting", "nll"]),
        "participant_metrics": participant,
        "seed_metrics": individual.groupby(["setting", "seed", "model"], as_index=False)[SCORES].mean(),
        "paired_comparisons": paired,
        "block_metrics": blocks,
        "calibration": pd.concat(calibration, ignore_index=True),
    }

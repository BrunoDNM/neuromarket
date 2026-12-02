"""Forward simulations and synthetic parameter recovery."""
import numpy as np
import pandas as pd

from neuromarket.data.igt import DECKS
from neuromarket.models.choice import AMVL, MODELS, Sequences, fit, simulate


def deck_schedule(training_data):
    """Reconstruct observed payoffs by deck and draw index, from training only."""
    length = training_data.choices.shape[1]
    gains = np.empty((4, length))
    losses = np.empty_like(gains)
    support = np.empty(4, dtype=int)
    for deck in range(4):
        sequences = [(g[a == deck], l[a == deck]) for a, g, l in
                     zip(training_data.choices, training_data.gains, training_data.losses, strict=True)]
        gain, loss = max(sequences, key=lambda pair: len(pair[0]))
        if len(gain) < 10:
            raise ValueError("At least ten observed draws per deck are required")
        if any(not (np.array_equal(g, gain[:len(g)]) and np.array_equal(l, loss[:len(l)]))
               for g, l in sequences):
            raise ValueError("A fixed schedule per deck is inconsistent with these training histories")
        support[deck] = len(gain)
        gains[deck] = np.r_[gain, np.resize(gain[-10:], length - len(gain))]
        losses[deck] = np.r_[loss, np.resize(loss[-10:], length - len(loss))]
    return gains, losses, support


def behavior_summary(choice):
    """Per-block deck shares, advantageous share, and previous-choice repeat rate."""
    repeat = np.r_[np.nan, (choice[1:] == choice[:-1]).astype(float)]
    for start in range(0, len(choice), 20):
        decks = choice[start:start + 20]
        shares = np.bincount(decks, minlength=4) / len(decks)
        yield start // 20 + 1, np.r_[shares, shares[2:].sum(), np.nanmean(repeat[start:start + 20])]


def forward_check(draws, rng, training, test, candidates, fold):
    records = []
    statistics = (*DECKS, "C/D share", "Repeat share")
    observed = np.array([[values for _, values in behavior_summary(a)] for a in test.choices]).mean(axis=0)
    gains, losses, support = deck_schedule(training)
    for name, params in candidates.items():
        replicates, extra = [], []
        for _ in range(draws):
            choices = [simulate(name, params, gains, losses, rng) for _ in test.choices]
            replicates.append(np.array([[values for _, values in behavior_summary(a)]
                                        for a in choices]).mean(axis=0))
            extra.append(np.mean([np.maximum(np.bincount(a, minlength=4) - support, 0).sum() / len(a)
                                  for a in choices]))
        lo, mean, hi = np.quantile(replicates, [0.025, 0.5, 0.975], axis=0)
        for block_index in range(len(observed)):
            for j, stat in enumerate(statistics):
                records.append({"fold": fold, "model": name, "block": block_index + 1, "statistic": stat,
                                "observed": observed[block_index, j], "median": mean[block_index, j],
                                "low": lo[block_index, j], "high": hi[block_index, j],
                                "replicates": draws, "extrapolated_draw_share": np.mean(extra)})
    return records


def recovery(config):
    """Recover known AMVL parameters for independently simulated heterogeneous agents."""
    model = MODELS[AMVL]
    trials = config["recovery_trials"]
    gain = np.repeat(np.array([[1.0], [1.0], [0.5], [0.5]]), trials, axis=1)
    loss = np.array([np.resize(pattern, trials) for pattern in [
        [0, 0, 2.5, 2.5, 2.5, 2.5, 0, 0, 0, 2.5],
        [0, 0, 0, 0, 12.5, 0, 0, 0, 0, 0],
        [0, 0, 0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0.5],
        [0, 0, 0, 0, 2.5, 0, 0, 0, 0, 0],
    ]])
    records = []
    for seed in config["recovery_seeds"]:
        rng = np.random.default_rng(seed)
        for agent in range(config["recovery_agents_per_seed"]):
            # Vary parameters over interior ranges while avoiding nearly deterministic policies.
            lower = [0.12, 0.55, 0.35, 0.015, 0.10, 0.10, -0.3]
            upper = [0.65, 3.00, 1.80, 0.250, 0.85, 0.90, 2.0]
            truth = rng.uniform(lower, upper)
            choice = simulate(AMVL, truth, gain, loss, rng)
            draw = np.zeros(len(choice), dtype=int)
            count = np.zeros(4, dtype=int)
            for t, deck in enumerate(choice):
                draw[t] = count[deck]
                count[deck] += 1
            data = Sequences(choice[None, :], gain[choice, draw][None, :], loss[choice, draw][None, :])
            found = fit(AMVL, data, rng, config["optimizer_starts"] + 2, config["optimizer_maxiter"])
            for index, param in model.free:
                records.append({"seed": seed, "agent": agent, "parameter": param.name,
                                "true": truth[index], "estimate": found.values[index],
                                "successful": found.successful,
                                "boundary": min(abs(found.values[index] - param.lower),
                                                abs(found.values[index] - param.upper)) < 1e-5})
    agents = pd.DataFrame(records)
    summary = []
    for parameter, g in agents.groupby("parameter"):
        error = g["estimate"] - g["true"]
        summary.append({"parameter": parameter, "agents": len(g), "bias": error.mean(),
                        "mae": error.abs().mean(), "rmse": (error.pow(2).mean()) ** 0.5,
                        "pearson": g["estimate"].corr(g["true"]),
                        "boundary_share": g["boundary"].mean(),
                        "optimizer_success_share": g["successful"].mean()})
    return agents, pd.DataFrame(summary)

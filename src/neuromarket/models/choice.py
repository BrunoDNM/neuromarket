"""Model definitions, bounded fitting, and sequential choice prediction."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from . import _kernel


@dataclass(frozen=True)
class Parameter:
    name: str
    lower: float
    upper: float
    initial: float


@dataclass(frozen=True)
class Model:
    name: str
    kernel: int
    parameters: tuple[Parameter | None, ...]
    fixed: tuple[float, ...] = (0, 0, 0, 0, 0, 0, 0)

    @property
    def free(self):
        return tuple((i, p) for i, p in enumerate(self.parameters) if p is not None)

    def unpack(self, unit):
        result = np.array(self.fixed, dtype=float)
        for x, (i, p) in zip(unit, self.free, strict=True):
            result[i] = p.lower + x * (p.upper - p.lower)
        return result

    def unit(self, values):
        return np.array([(values[i] - p.lower) / (p.upper - p.lower) for i, p in self.free])

    def default(self):
        result = np.array(self.fixed, dtype=float)
        for i, p in self.free:
            result[i] = p.initial
        return result


RATE = Parameter("learning_rate", 0.005, 0.995, 0.25)
BETA = Parameter("inverse_temperature", 0, 20, 2)
LOSS = Parameter("loss_weight", 0, 5, 1)
STICK = Parameter("perseveration", -3, 6, 0.5)
AMVL_PARAMS = (
    RATE, BETA, LOSS,
    Parameter("base_decay", 0, 0.75, 0.04),
    Parameter("adaptive_decay", 0, 1, 0.2),
    Parameter("adaptive_rate", 0, 1, 0.2),
    STICK,
)
FREQUENCY = "Frequency"
MARKOV = "Previous choice"
AMVL = "AMVL"
ESTABLISHED = (FREQUENCY, MARKOV, "Q-learning", "Sticky Q", "EVL", "PVL-Delta", "PVL-Decay")
ABLATIONS = {
    "AMVL constant decay": (4, 0),
    "AMVL symmetric": (2, 1),
    "AMVL constant rate": (5, 0),
    "AMVL no stickiness": (6, 0),
}
MODELS = {
    "Q-learning": Model("Q-learning", 0, (RATE, BETA)),
    "Sticky Q": Model("Sticky Q", 4, (RATE, BETA, None, None, None, None, STICK),
                      (0, 0, 1, 0, 0, 0, 0)),
    "EVL": Model("EVL", 1, (RATE, Parameter("consistency", -5, 5, 0),
                            Parameter("gain_attention", 0, 1, 0.5))),
    "PVL-Delta": Model("PVL-Delta", 2, (RATE, BETA, LOSS, Parameter("curvature", 0.05, 1, 0.5))),
    "PVL-Decay": Model("PVL-Decay", 3, (Parameter("retention", 0, 0.995, 0.5), BETA, LOSS,
                                        Parameter("curvature", 0.05, 1, 0.5))),
    AMVL: Model(AMVL, 4, AMVL_PARAMS),
}
for name, (index, value) in ABLATIONS.items():
    params = list(AMVL_PARAMS)
    params[index] = None
    fixed = [0.0] * len(params)
    fixed[index] = value
    MODELS[name] = Model(name, 4, tuple(params), tuple(fixed))


@dataclass(frozen=True)
class Sequences:
    choices: np.ndarray
    gains: np.ndarray
    losses: np.ndarray

    def __post_init__(self):
        shape = self.choices.shape
        if (len(shape) != 2 or 0 in shape or shape != self.gains.shape or shape != self.losses.shape
                or self.choices.dtype != np.uint8 or (self.choices > 3).any()):
            raise ValueError("Expected aligned non-empty arrays of trial outcomes and deck indices 0–3")

    def subset(self, participants, stop=None):
        return Sequences(
            np.ascontiguousarray(self.choices[participants, :stop], dtype=np.uint8),
            np.ascontiguousarray(self.gains[participants, :stop], dtype=np.float64),
            np.ascontiguousarray(self.losses[participants, :stop], dtype=np.float64),
        )


@dataclass
class Fit:
    values: np.ndarray
    nll: float
    successful: bool = True
    starts: tuple = ()


def estimate_frequency(data: Sequences, transitions: bool):
    a = data.choices
    if not transitions:
        counts = np.bincount(a.ravel(), minlength=4) + 1
        return counts / counts.sum()
    counts = np.ones((5, 4))
    np.add.at(counts[4], a[:, 0], 1)
    np.add.at(counts, (a[:, :-1].ravel(), a[:, 1:].ravel()), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def nll(model: Model, params, data: Sequences):
    return _kernel.rollout(model.kernel, data.choices.shape[1], params, data.choices,
                           data.gains, data.losses, None)


def predict(name, params, data: Sequences):
    a = data.choices
    if name == FREQUENCY:
        return np.broadcast_to(params, (*a.shape, 4))
    if name == MARKOV:
        prior = np.pad(a[:, :-1], ((0, 0), (1, 0)), constant_values=4)
        return params[prior]
    output = np.empty((*a.shape, 4))
    model = MODELS[name]
    _kernel.rollout(model.kernel, a.shape[1], params, a, data.gains, data.losses, output)
    return output


def fit(name, data, rng, starts, maxiter):
    if name in (FREQUENCY, MARKOV):
        values = estimate_frequency(data, name == MARKOV)
        observed = predict(name, values, data)[*np.indices(data.choices.shape), data.choices]
        return Fit(values, float(-np.log(observed).sum()))
    model = MODELS[name]
    initial = [model.unit(model.default()), *rng.uniform(0.05, 0.95, (starts - 1, len(model.free)))]
    results = [
        minimize(lambda x: nll(model, model.unpack(x), data), x0, method="L-BFGS-B",
                 bounds=[(0, 1)] * len(x0), options={"maxiter": maxiter, "ftol": 1e-10})
        for x0 in initial
    ]
    best = min(results, key=lambda result: result.fun)
    if not np.isfinite(best.fun):
        raise ValueError(f"No finite optimum for {name}")
    diagnostics = tuple((float(r.fun), bool(r.success), int(r.nit), int(r.status)) for r in results)
    return Fit(model.unpack(best.x), float(best.fun), bool(best.success), diagnostics)


def adapt(name, population, prefix, penalty, maxiter):
    """Re-estimate loss weight and stickiness when present, using the prefix only."""
    model = MODELS[name]
    free = [i for i, (_, param) in enumerate(model.free) if param.name in ("loss_weight", "perseveration")]
    center = model.unit(population)
    center = np.clip(center, 0, 1)

    def values(x):
        updated = center.copy()
        updated[free] = x
        return model.unpack(updated)

    # x uses normalized parameter ranges, so one fixed penalty applies to both.
    result = minimize(lambda x: nll(model, values(x), prefix) + penalty * np.sum((x - center[free]) ** 2),
                      center[free], method="L-BFGS-B", bounds=[(0, 1)] * len(free),
                      options={"maxiter": maxiter, "ftol": 1e-10})
    params = values(result.x)
    return Fit(params, nll(model, params, prefix), bool(result.success))


def simulate(name, params, gains, losses, rng):
    n = gains.shape[1]
    uniforms = rng.random(n)
    if name not in (FREQUENCY, MARKOV):
        model = MODELS[name]
        return _kernel.simulate(model.kernel, params, gains, losses, uniforms)
    choices = np.empty(n, dtype=np.uint8)
    previous = 4
    for t in range(n):
        probabilities = params if name == FREQUENCY else params[previous]
        previous = min(int(np.searchsorted(np.cumsum(probabilities), uniforms[t], side="right")), 3)
        choices[t] = previous
    return choices

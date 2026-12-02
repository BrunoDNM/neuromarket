import numpy as np
import pytest

from neuromarket.models.choice import (
    ABLATIONS, AMVL, ESTABLISHED, MODELS, Sequences, adapt, fit, nll, predict, simulate,
)


def data():
    a = np.array([[0, 0, 1, 2, 1, 3], [3, 1, 3, 1, 2, 0]], dtype=np.uint8)
    return Sequences(a, np.ones(a.shape), np.array([[0, 2, 0, 1, 0, 2], [0, 3, 0, 0, 3, 0]], dtype=float))


@pytest.mark.parametrize("name", (*ESTABLISHED, AMVL, *ABLATIONS))
def test_probabilities_and_no_future_history(name):
    original = data()
    params = fit(name, original, np.random.default_rng(8), 2, 100).values
    p = predict(name, params, original)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(axis=-1), 1)
    changed = data()
    changed.choices[:, 3:] = (changed.choices[:, 3:] + 1) % 4
    changed.gains[:, 3:] = 100
    changed.losses[:, 3:] = 150
    q = predict(name, params, changed)
    np.testing.assert_allclose(p[:, :4], q[:, :4], atol=0, rtol=0)
    np.testing.assert_allclose(p[0], predict(name, params, original.subset([0]))[0])
    if name in MODELS:
        assert nll(MODELS[name], params, original) == pytest.approx(
            -np.log(np.take_along_axis(p, original.choices[..., None], axis=-1)).sum())


def softmax(values):
    x = np.exp(values - max(values))
    return x / x.sum()


@pytest.mark.parametrize(("name", "trial_2_value", "beta"), [
    ("Q-learning", 0.2, 2), ("PVL-Delta", 0.2, 2), ("PVL-Decay", 1, 2),
    ("EVL", 0.1, 1),
])
def test_established_equations(name, trial_2_value, beta):
    observed = data().subset([0], 2)
    p = MODELS[name].default()
    p[0] = 0.2
    p[1] = 0 if name == "EVL" else 2
    np.testing.assert_allclose(predict(name, p, observed)[0, 1], softmax(np.array([trial_2_value * beta, 0, 0, 0])))


def test_amvl_matches_independent_reference_recurrence():
    p = np.array([0.3, 1.2, 1.7, 0.1, 0.6, 0.9, 0.8])
    observed = data().subset([0])
    expected = []
    values = np.zeros(4)
    surprise = 0
    previous = None
    for deck, gain, loss in zip(observed.choices[0], observed.gains[0], observed.losses[0], strict=True):
        logits = p[1] * values
        if previous is not None:
            logits[previous] += p[6]
        expected.append(softmax(logits))
        net = gain - loss
        utility = net if net >= 0 else p[2] * net
        error = utility - values[deck]
        rate = p[0] + (1 - p[0]) * p[5] * surprise
        values[np.arange(4) != deck] *= (1 - p[3]) * (1 - p[4] * surprise)
        values[deck] += rate * error
        surprise = 0.8 * surprise + 0.2 * abs(error) / (1 + abs(error))
        previous = deck
    np.testing.assert_allclose(predict(AMVL, p, observed)[0], expected)


def test_simulation_and_prefix_fit_are_reproducible():
    p = MODELS[AMVL].default()
    gains = np.ones((4, 20))
    losses = np.zeros_like(gains)
    draws = [simulate(AMVL, p, gains, losses, np.random.default_rng(83)) for _ in range(2)]
    np.testing.assert_array_equal(*draws)
    observed = data().subset([0], 4)
    result = adapt(AMVL, p, observed, 1, 120)
    np.testing.assert_allclose(result.values[[0, 1, 3, 4, 5]], p[[0, 1, 3, 4, 5]])
    assert result.nll <= nll(MODELS[AMVL], p, observed) + 1e-8

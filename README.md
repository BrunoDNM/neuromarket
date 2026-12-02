# NeuroMarket

Can a model predict someone’s next choice better if it adjusts how quickly it forgets after an unexpected outcome? NeuroMarket tests this idea using the Iowa Gambling Task, where people draw repeatedly from four decks that yield different gains and losses. It compares predictions for people whose choices were held out from model training.

## What the study found

- The published behavioral data supplied **5,900 pre-break choices from 59 participants**. The adaptive model scored **1.288** on average predictive log loss, compared with **1.269** for the established PVL-Decay model. Lower is better. The paired 95% interval for the difference was **+0.0071 to +0.0304 nats per choice**.
- Adjusting two parameters to each person’s first 40 trials raised simple choice accuracy, but the change in log loss was uncertain.
- A simulation showed that the fitting procedure struggled to recover the model’s adaptive forgetting parameter even when its true value was known.

The study covers one student cohort and one task. It estimates behavioral predictions and does not test brain activity or experimentally vary how the decks change.

## Explore the results

Use Python 3.11+ and a C compiler on Linux, macOS or WSL. The app opens saved aggregate results.

```sh
python -m venv .venv
source .venv/bin/activate
python scripts/build_kernel.py
python -m pip install -e '.[dev,dashboard]'
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

See the [technical guide](TECHNICAL.md), [results and limitations](reports/results.md), and [dataset attribution](reports/dataset.md).

The project code is available under the [MIT License](LICENSE).

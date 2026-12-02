# Research design and reproduction

The [dataset report](reports/dataset.md) describes the public [Mendeley Data v2 release](https://data.mendeley.com/datasets/2pw2m39yct/2) (DOI 10.17632/2pw2m39yct.2, CC BY 4.0), from students at the University of Guadalajara. The analysis uses behavioral CSVs only and excludes EEG. The [acquisition manifest](configs/mendeley-v2.json) pins the publisher files and checksums. Ingestion verifies 59 sequences of 200 choices, harmonizes gains/losses and uses the first 100 choices per person in the primary test. The extended segment is descriptive.

The [protocol](reports/protocol.md) defines repeated nested participant-held-out evaluation, training-only selection of the comparator, and separate prefix calibration. [Model equations](reports/models.md) cover PVL-Decay, PVL-Delta, EVL, Q-learning and Adaptive Memory Valence Learning (AMVL). [Primary configuration](configs/primary.json) records split, simulation and bootstrap seeds. One-step negative log likelihood (NLL, in nats per choice) is primary, with accuracy and multiclass Brier score secondary. The bootstrap resamples participants conditional on their saved predictions.

PVL-Decay was selected in all 15 outer folds. AMVL minus PVL-Decay was +0.01889 nats per choice [0.00709, 0.03041]. The adaptive decay ablation performed slightly better than full AMVL, and recovery for adaptive decay on 48 synthetic agents had Pearson r of 0.07. In the separate prefix calibration experiment, accuracy rose from 41.82% to 45.92% while the NLL difference was +0.04883 [−0.03423, +0.14609]. These are predictive and simulation results. A single task and cohort and weak parameter recovery limit interpretation. [Results and limitations](reports/results.md) · [Paired comparisons](results/primary/paired_comparisons.csv) · [Synthetic recovery summary](results/primary/synthetic_recovery_summary.csv) · [Literature](reports/literature.md)

## Run a full local analysis

With Python and the C extension installed as in the README, run the pinned behavioral downloader and write to a separate directory:

```sh
python scripts/download_data.py
neuromarket ingest
neuromarket experiment --config configs/primary.json --output results/reproduction
NEUROMARKET_RUN=results/reproduction python -m pytest -q
NEUROMARKET_RUN=results/reproduction python -m streamlit run dashboard/app.py
```

The [run manifest](results/primary/run.json) preserves original file hashes. The archive retains aggregate empirical tables, fold-level diagnostics and synthetic recovery. Participant-level predictions, split membership, prefix estimates and behavior tables stay local. The dashboard displays participant views when those tables exist in a local complete run. Numerical results can vary with libraries and CPU architecture. The dataset license covers the source data; the project code is available under the [MIT License](LICENSE).

# Results

The empirical analysis used 5,900 choices from the first 100 trials of 59 participants. Each participant supplied one held-out sequence per split seed. The remaining 5,900 choices appear in the descriptive analysis. See the [run provenance and data audit](../results/primary/run.json).

## Population prediction

**The primary hypothesis was unsupported.** PVL-Decay was selected in all 15 outer folds by inner validation. AMVL had a mean held-out NLL of 1.28775 nats per choice, versus 1.26885 for PVL-Decay. The paired AMVL-minus-PVL-Decay difference was **+0.01889** (95% participant-bootstrap interval +0.00709 to +0.03041). AMVL had lower NLL for 20 of 59 participants. The difference favored PVL-Decay under all three split seeds (+0.02252, +0.01714, and +0.01701 nats). The approximate two-sided sign-flip result was $p=0.0026$.

| Population model | NLL | 95% participant interval | Accuracy | Brier |
| --- | ---: | ---: | ---: | ---: |
| PVL-Decay / selected comparator | 1.26885 | [1.22876, 1.30824] | 39.27% | 0.68532 |
| PVL-Delta | 1.28623 | [1.25378, 1.31777] | 39.44% | 0.69688 |
| AMVL | 1.28775 | [1.25418, 1.31969] | 39.87% | 0.69219 |
| Sticky Q | 1.33298 | [1.30158, 1.36320] | 37.16% | 0.71765 |
| Previous choice | 1.33928 | [1.30933, 1.36867] | 36.47% | 0.72529 |
| EVL | 1.34129 | [1.32613, 1.35521] | 36.43% | 0.72700 |
| Q-learning | 1.34683 | [1.33241, 1.36078] | 39.62% | 0.72562 |
| Frequency | 1.35699 | [1.34375, 1.37019] | 33.61% | 0.73561 |

NLL and cross-entropy are the same statistic under one-hot observations. Accuracy ignores how much probability models assign to alternatives, so its ranking can differ. [All scores and intervals](../results/primary/model_summary.csv) · [Paired comparisons](../results/primary/paired_comparisons.csv) · [Fold selection](../results/primary/inner_selection.csv) · [Per-seed results](../results/primary/seed_metrics.csv)

## Ablations

| Reference for full AMVL | AMVL − reference NLL | 95% paired interval | Exploratory Holm-adjusted $p$ |
| --- | ---: | ---: | ---: |
| Constant decay | +0.00096 | [+0.00043, +0.00154] | 0.0105 |
| Symmetric valence | −0.03137 | [−0.05301, −0.01240] | 0.0126 |
| Constant learning rate | +0.00026 | [+0.00006, +0.00048] | 0.0660 |
| No previous-choice term | −0.00295 | [−0.00836, +0.00252] | 0.9041 |

Valence asymmetry contributed the largest improvement among the AMVL components. Allowing surprise-dependent decay slightly worsened NLL. The constant-learning-rate model also scored slightly better, with weak evidence after multiplicity adjustment. The interval for the previous-choice term spans zero. In pooled AMVL fits, adaptive decay was at a bound in 15 of 15 folds and the adaptive learning rate in 13 of 15. [Ablation outputs](../results/primary/paired_comparisons.csv) · [Population-fold parameters](../results/primary/population_parameters.csv)

## Participant prefix calibration

Calibrating loss weight and perseveration on trials 1–40 raised accuracy from 41.82% to 45.92% and lowered the Brier score from 0.6886 to 0.6651 on trials 41–100. NLL went from 1.28335 to 1.33218. The paired difference was +0.04883 with a 95% interval of −0.03423 to +0.14609. The results do not establish a participant-level calibration benefit under the primary scoring rule. Estimates from short prefixes combine individual differences with estimation noise. [Calibration results](../results/primary/model_summary.csv) · [Reproduce participant-level diagnostics](../TECHNICAL.md#run-a-full-local-analysis)

## Behavior, forward checks, and recovery

The observed C/D share rose from 46.7% in block 1 to 53.5% in block 5, with variation between blocks. Mean end-of-block credits were 1,527 at trial 20 and recovered to 1,903 at trial 100. [Aggregate observed behavior](../results/primary/behavior_summary.csv) · [Blockwise predictive scores](../results/primary/block_metrics.csv) · [Classwise reliability bins](../results/primary/calibration.csv)

Across 25 held-out fold-by-block checks, observed C/D share fell within the simulated 95% range 14 times for AMVL and 21 for PVL-Decay. Observed repeat share fell within the range 14 and 11 times, respectively. These descriptive counts show where the simulated models miss features of full observed trajectories. Average schedule extrapolation was under 1% of draws in every model-fold combination. [Forward simulation diagnostics](../results/primary/forward_checks.csv)

Of 1,875 optimizer starts, 99.84% reported convergence. The median gap across AMVL outer starts was near zero, and the largest gap was 0.0841 nats per training choice, indicating that some starts converged to inferior solutions. In 48 synthetic agents, parameter recovery was strongest for perseveration (Pearson $r=0.93$). Adaptive decay had $r=0.07$ with about 60% of estimates at a bound, and adaptive learning had $r=0.40$ with about 85% at a bound. This limits interpretation of the empirical adaptive coefficients. [Optimization starts](../results/primary/optimizer_starts.csv) · [Synthetic recovery](../results/primary/synthetic_recovery_summary.csv)

## Limitations

- This is one student cohort and one task implementation. The first 100 trials define the primary estimand, and the extended segment was used descriptively.
- One-step scores condition on observed previous choices and outcomes. Forward checks depend on a payoff schedule reconstructed from training histories and extrapolated at its tail.
- The surprise trace can respond to a rare large penalty even in a stable payoff schedule. The dataset lacks an experimental volatility manipulation, so the study cannot estimate an interaction between adaptive forgetting and objective volatility.
- Adaptive decay, base decay, and adaptive learning can produce similar choice trajectories. The recovery diagnostic uses longer, simulated sequences and a correctly specified generating family. Even under these conditions several coefficients are weakly identifiable.
- Repeated folds share training data. The reported intervals resample fixed participant predictions and omit uncertainty from model retraining and cross-site replication.
- The candidate model was evaluated against interpretable reference models. Neural and hierarchical models were outside this comparison. Behavioral likelihoods offer no direct evidence about neurological mechanisms.

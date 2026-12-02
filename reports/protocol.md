# Research plan and experimental protocol

**Question.** Can AMVL improve next-deck choice prediction for new Iowa Gambling Task participants given their observed past trial histories?

**Primary hypothesis.** AMVL has a lower participant-average out-of-sample sequential negative log-likelihood (NLL) than a training-selected reference model. A fixed comparison set includes smoothed marginal and previous-choice probabilities, Q-learning, Sticky Q, EVL, PVL-Delta, and PVL-Decay.

**Secondary hypotheses.** The asymmetry and adaptive mechanisms could improve prediction by themselves. A separately calibrated version may benefit from individual variation in loss weighting and choice persistence. This design can compare adaptive mechanisms within this dataset. Differential effects across experimentally manipulated uncertainty and comparison against neural models would require other experiments.

## Population transfer

1. Use all valid participants and the first 100 trials before the documented rest. The second segment is available for descriptive summaries.
2. Repeat five-fold participant cross-validation with three fixed split seeds. Every participant is tested once in each repeat. They do not appear in training or validation for the fold in which they are tested.
3. In each outer training set, run three inner participant folds. Select the established or control model with the lowest average validation NLL. Refit it on the outer training participants. Fit AMVL and its ablations on the same outer training set. Parameters, initial state, bounds, and score definitions are fixed in the supplied configuration and source before scoring.
4. Estimate continuous parameters by bounded L-BFGS-B on summed training NLL. Use five starts, including a hand-set starting point and four draws over the interior of the scaled bounds. Keep the minimum objective and record all starts. Frequency and previous-choice controls use count estimates with fixed Laplace smoothing.
5. On the held-out participant, score the probability of trial $t$ before incorporating the observed choice and its outcome at $t$. The model carries forward values from observed history with parameters frozen. The primary estimand is one-step prediction for a new participant from this task and cohort.

## Participant prefix calibration

Use trials 1–40 to update only the held-out participant's loss weight and perseveration. The other five AMVL parameters remain at their outer population fit. Penalize the squared distance from the outer fit on a unit-scaled parameter range, with a fixed coefficient of 1 added to the summed prefix NLL. Predict trials 41–100 with the calibrated parameters frozen. Compare with the unchanged population fit scored on exactly the same suffix. Both fits update choice-state values when past outcomes become available. Parameter distributions are exploratory.

## Scoring and inference

NLL means $-\log p(a_t)$ in natural-log units per trial and equals the cross-entropy against the observed one-hot targets. The multiclass Brier score is the sum of squared deviations across the four decks. Accuracy assigns equal credit among tied argmax choices. Saved choice labels use the first deck in alphabetical order to resolve exact ties. Reliability bins use equal-width classwise probabilities. Behavioral and predictive curves use 20-trial blocks, with a separate trial-indexed NLL table.

Aggregate within participant and seed, then average the three split seeds within each participant, then average participants. Bootstrap the participant summaries with 10,000 paired resamples and report 95% percentile intervals. The primary contrast is AMVL minus the inner-selected comparator. A negative difference favors AMVL. Report a two-sided participant sign-flip test as an approximate sensitivity diagnostic under symmetric participant differences and Holm-adjust other sign-flip results across the exploratory comparisons. All exploratory intervals are nominal. Repeated CV folds share training participants, and resampling fixed out-of-fold predictions omits retraining and external-site uncertainty. The cohort and hypotheses were defined for this project and the analysis was not preregistered. [Varma and Simon (2006)](https://doi.org/10.1186/1471-2105-7-91) · [Bates, Hastie, and Tibshirani (2024)](https://arxiv.org/abs/2104.00673)

## Simulation and optimization checks

- **Forward choice trajectories.** For each outer fold of the first split seed, rebuild a deck-by-draw payoff table from outer training histories only. Shared observed draws must agree. For unseen deck draws, the last observed ten-card sequence repeats. Each replicate generates a simulated cohort with the outer test fold's size using the fitted model and simulated outcomes following sampled choices. Compare block deck shares, C/D share, and repeat rate to the observed held-out fold. Report extrapolated payoff use and 2.5th–97.5th percentiles across 60 simulations per model and fold. These plug-in bands describe replicated cohorts.
- **Parameter recovery.** Generate 48 heterogeneous simulated AMVL agents with 200 choices each under a stylized IGT-like schedule, using three seeds. Estimate all seven parameters with seven starts per agent. Report Pearson correlation, bias, MAE, RMSE, and boundary frequency. This controlled recovery check uses the same model family for generation and fitting and longer histories than the empirical analysis.
- **Optimizer starts.** Report each fit's final likelihood, gap per training trial from the best start for that fit, exit status, and iteration count. Spread across starts indicates sensitivity to initialization. Compare metrics across split seeds as a separate stability check.

# Mathematical model specification

Let $a_t$ be the selected deck on trial $t$, $g_t$ the gain, $\ell_t$ the nonnegative loss, and $r_t=g_t-\ell_t$. Both outcome components are divided by 100 credits before modeling. Each participant starts with $Q_{1,k}=0$ for all four decks. Choice likelihoods use the state *before* observing that trial's choice or outcome.

```math
p(a_t=k \mid H_{t-1}) = \frac{\exp(z_{t,k})}{\sum_{j=1}^{4}\exp(z_{t,j})}
```

## Reference models

- **Frequency.** A categorical distribution with $p(k)=(n_k+1)/(N+4)$, counting all choices of the training participants.
- **Previous choice.** Separate smoothed categorical distributions condition on the previous deck (and a separate distribution for trial 1). Each row uses one pseudo-count per deck.
- **Q-learning.** Immediate-reward Q-learning with discount zero. The selected deck gets $Q_{t+1,a_t}=Q_{t,a_t}+\alpha(r_t-Q_{t,a_t})$. Other values retain their prior state. The logits are $z_{t,k}=\beta Q_{t,k}$.
- **Sticky Q.** The same update with $z_{t,k}=\beta Q_{t,k}+\rho\,\mathbf{1}[a_{t-1}=k]$. The previous-choice term is zero on trial 1. This control makes the comparison with AMVL more specific to outcome and memory processes.
- **EVL.** Utility $u_t=w g_t-(1-w)\ell_t$ replaces $r_t$ in the delta rule, with $z_{t,k}=(t/10)^c Q_{t,k}$ after credit scaling.
- **PVL-Delta.** Let $u_t=r_t^\eta$ when $r_t\geq0$ and $u_t=-\lambda(-r_t)^\eta$ otherwise. Apply the same delta rule using $u_t$ and a constant inverse temperature.
- **PVL-Decay.** Use the prospect utility above, $Q_{t+1,k}=A Q_{t,k}+\mathbf{1}[a_t=k]u_t$, and a constant inverse temperature. A freely fitted $\beta$ directly parameterizes the trial-independent PVL logit scale.

## Adaptive Memory Valence Learning

The previous choice can add a logit offset. A fixed gain coefficient sets the utility scale relative to net losses. Surprise is an exponentially weighted moving average of bounded absolute prediction errors, starting at $s_1=0$. Surprise accumulated through trial $t-1$ determines how new information on trial $t$ updates memory.

```math
\begin{aligned}
z_{t,k}&=\beta Q_{t,k}+\rho\,\mathbf{1}[a_{t-1}=k] \\
u_t&=\begin{cases}r_t & r_t\geq 0 \\ \lambda r_t & r_t<0\end{cases} \\
\delta_t&=u_t-Q_{t,a_t} \\
\alpha_t&=\alpha_0+(1-\alpha_0)\gamma s_t \\
R_t&=(1-d_0)(1-d_1s_t) \\
Q_{t+1,a_t}&=Q_{t,a_t}+\alpha_t\delta_t \\
Q_{t+1,k}&=R_t Q_{t,k},\quad k\neq a_t \\
s_{t+1}&=0.8s_t+0.2\frac{|\delta_t|}{1+|\delta_t|}.
\end{aligned}
```

The baseline chosen-deck learning rate $\alpha_0$ and unchosen-deck decay $d_0$ control distinct updates. The sensitivity $\gamma$ raises the chosen-deck learning rate on trials preceded by more surprise, and $d_1$ further discounts unchosen values. The fixed smoothing window avoids fitting a second timescale from one short history. The logit coefficient $\rho$ captures repetition or alternation above changes in utility.

| AMVL parameter | Fitting bounds |
| --- | --- |
| Baseline learning $\alpha_0$ | [0.005, 0.995] |
| Inverse temperature $\beta$ | [0, 20] |
| Net-loss weight $\lambda$ | [0, 5] |
| Base decay $d_0$ | [0, 0.75] |
| Adaptive decay $d_1$ | [0, 1] |
| Adaptive learning $\gamma$ | [0, 1] |
| Previous-choice coefficient $\rho$ | [−3, 6] |

Ablations fix one coefficient and refit the others on identical training groups. Constant decay fixes $d_1=0$ while retaining $d_0$. Symmetric valence fixes $\lambda=1$. Constant learning fixes $\gamma=0$. Removing stickiness fixes $\rho=0$. Sticky Q corresponds to removing all three adaptive or asymmetric mechanisms and base decay together.

Conditional likelihoods multiply along a sequence by the chain rule. They are evaluated in log space with a stable log-sum-exp. The bounded parametrization removes a free overall utility multiplier. Remaining tradeoffs include inverse temperature versus utility weighting, base versus adaptive forgetting, and baseline versus adaptive updating. These tradeoffs matter especially when surprise has little variation or a participant seldom draws from some decks. Parameter recovery and boundary diagnostics assess practical identifiability.

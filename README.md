# Hidden Markov Models: Kalman Filtering, Smoothing and Change-Point Detection

How do you track something you cannot observe directly, when all you have are noisy measurements of it? This repository is a research study of hidden Markov models and state-space models that answers the question on two classic problems: following a fading wireless channel, and detecting abrupt shifts in a noisy signal.

Every algorithm is implemented from scratch in NumPy and tested on simulated data, where the true hidden signal is known and the estimates can be scored against it.

I carried out this study at UC San Diego under the supervision of Prof. Ery Arias-Castro, working from *Inference in Hidden Markov Models* (Cappé, Moulines and Rydén, 2005). The [slides](Hidden_Markov_Chains%20%283%29.pdf) introduce the theory.

## Results at a glance

| Problem | Method | Result |
| --- | --- | --- |
| Track a fading wireless channel when the transmitted bits are known | Kalman predictor, Kalman filter, RTS smoother | Error (RMSE) falls from 0.59 to 0.37 to 0.32 as each stage is added, and the 95% intervals contain the truth 95–96% of the time |
| Choose the filter's parameters from the data alone | Maximum likelihood on the filter's prediction errors | Recovers σ<sub>u</sub> = 0.46 (true value 0.50). A joint search recovers (ρ, σ<sub>u</sub>, σ<sub>v</sub>) = (0.93, 0.51, 0.61) against true values (0.95, 0.50, 0.50) |
| Detect abrupt level shifts in a noisy signal | Gibbs sampler built on the Kalman filter, plus a particle filter for online use | 15 of 25 change points found with no false alarms. The level is recovered with RMSE 0.24 under noise of standard deviation 0.5 |
| Recover the bits and the channel at the same time | Gibbs sampler | [Work in progress](#3-work-in-progress-unknown-bits), no final results yet |

## 1. Tracking a Rayleigh fading channel

A wireless signal that reaches a phone after bouncing off buildings has a strength that drifts at random over time. The receiver sees the transmitted bit $`C_k \in \{-1, +1\}`$ multiplied by this hidden fading coefficient $W_k$, plus noise:

```math
W_{k+1} = \rho\, W_k + U_k, \qquad Y_k = W_k\, C_k + V_k
```

with $U_k \sim \mathcal{N}(0, \sigma_u^2)$ and $V_k \sim \mathcal{N}(0, \sigma_v^2)$. When the bits are known, this is a linear Gaussian model, and the Kalman filter gives the best possible estimate of $W_k$.

I implemented three estimators and compared them on the same data:

- **Prediction** uses the observations before time $k$.
- **Filtering** adds the observation at time $k$.
- **Smoothing** (Rauch–Tung–Striebel) uses the whole record, past and future.

![True fading coefficient with predicted, filtered and smoothed estimates, and their errors](figures/kalman_predict_filter_smooth.png)

Each stage uses more data and is more accurate: RMSE is 0.59 for prediction, 0.37 for filtering and 0.32 for smoothing (ρ = 0.95, σ<sub>u</sub> = σ<sub>v</sub> = 0.5, 200 time steps).

The filter also reports how uncertain it is, and that uncertainty is honest. Of the smoothed errors, 68.5% fall within one predicted standard deviation and 96.0% within two, against 68.3% and 95.4% for an ideal Gaussian.

### Choosing the parameters from data

A Kalman filter is only as good as its parameters. If the assumed process noise σ<sub>u</sub> is too small, the filter trusts its model too much and lags behind the signal. If it is too large, the filter chases the measurement noise.

The filter's own prediction errors give a likelihood for any candidate parameter, so the parameters can be chosen without ever seeing the hidden signal. On simulated data the likelihood peaks at σ<sub>u</sub> = 0.46 (true value 0.50), which is also where the estimation error is lowest:

![Estimation error and prediction log-likelihood as functions of the assumed process noise](figures/sigma_u_likelihood.png)

## 2. Change-point detection

Here the hidden signal is a level that stays almost constant and occasionally jumps to a new value: a sensor baseline after a fault, or a process mean after an intervention. At each step a change happens with probability $p$:

```math
W_{k+1} = \begin{cases} W_k + \text{small drift} & \text{no change } (C_k = 0) \\ \text{new draw from } \mathcal{N}(0, R^2) & \text{change } (C_k = 1) \end{cases} \qquad Y_k = W_k + S\, V_k
```

Neither the level nor the change times are observed. I estimate both with a Gibbs sampler that alternates between two steps:

1. Given the change times, draw the whole level trajectory with a Kalman filter followed by backward sampling (FFBS).
2. Given the level, draw each change indicator from its posterior probability.

![Recovered level and posterior probability of a change at each time step](figures/change_point_detection.png)

*Top: level recovered by the Kalman filter and RTS smoother when the change times are given. Bottom: probability of a change at each step, estimated by the Gibbs sampler from the observations alone.*

On this 300-step signal the sampler finds 15 of the 25 true change points and raises no false alarms. The ones it misses are small jumps or changes only a few steps apart. Across four scenarios with different noise levels and change rates, the error on the level stays between 2% and 6% of the signal's range.

A bootstrap particle filter is also implemented for the online case, where a decision is needed a few steps after each observation and the full record is not available.

## 3. Work in progress: unknown bits

In a real receiver the bits are what you want to recover, so they are unknown and have to be estimated together with the channel. This part of the study is started but not finished. The code is in [`Kalman_unknown_Ck.ipynb`](notebooks/Kalman_unknown_Ck.ipynb) and in the last part of [`kalman_rayleigh.ipynb`](notebooks/kalman_rayleigh.ipynb), and there are no final results yet.

## Repository layout

| Path | Contents |
| --- | --- |
| [`notebooks/kalman_rayleigh.ipynb`](notebooks/kalman_rayleigh.ipynb) | Main study of the fading channel: model, Kalman predictor, filter and smoother, error analysis. The last part, on unknown bits, is unfinished |
| [`notebooks/rayleigh_fading_channel.ipynb`](notebooks/rayleigh_fading_channel.ipynb) | Compact version on a complex-valued channel, with a Monte Carlo comparison over 100 runs |
| [`notebooks/parameter_choice.ipynb`](notebooks/parameter_choice.ipynb) | Parameter selection by maximum likelihood |
| [`notebooks/Kalman_unknown_Ck.ipynb`](notebooks/Kalman_unknown_Ck.ipynb) | Gibbs sampler for unknown bits (work in progress) |
| [`notebooks/change_point.ipynb`](notebooks/change_point.ipynb) | Change-point model, with each function explained against the book |
| [`notebooks/Study_sample.ipynb`](notebooks/Study_sample.ipynb) | Change-point detection end to end: results, error statistics, four scenarios |
| [`src/hmm_project/`](src/hmm_project) | The algorithms as a reusable Python package |
| [`Hidden_Markov_Chains (3).pdf`](Hidden_Markov_Chains%20%283%29.pdf) | Slides: Markov chains, HMMs, state-space models, the Kalman filter |

## Running the code

```bash
git clone https://github.com/elsaflts/HMM_Study.git
cd HMM_Study
pip install numpy scipy matplotlib jupyter
jupyter notebook notebooks/
```

The algorithms can also be used directly from the package:

```python
import sys; sys.path.insert(0, "src")
import numpy as np
from hmm_project.change_point import simulate_change_point, gibbs_change_points

params = {"p": 0.06, "R_std": 2.0, "S_std": 0.5, "w0_mean": 0.0, "w0_var": 25.0, "q0_std": 0.2}
C, W, Y = simulate_change_point(300, params, seed=0)   # change times, hidden level, noisy signal
out = gibbs_change_points(Y, params, n_iter=1500, burn_in=500, thin=5, rng=np.random.default_rng(0))
print(np.flatnonzero(out["post_prob"] > 0.5))          # detected change points
```

## Methods

Kalman filter and one-step predictor · Rauch–Tung–Striebel smoother · forward filtering, backward sampling · Gibbs sampling · bootstrap particle filter with systematic resampling · maximum likelihood from innovations · Monte Carlo evaluation · calibration checks on standardized errors

## Reference

O. Cappé, E. Moulines and T. Rydén, *Inference in Hidden Markov Models*, Springer, 2005. The fading channel is Example 1.3.9 and the change-point model is Example 1.3.10.

# Quant Pricing Engine

A reproducible computational finance research project comparing European option pricing under geometric Brownian motion and Heston stochastic volatility. The objective is to distinguish numerical sampling error, time-discretization error and model differences, then examine how stochastic variance shapes model-implied volatility.

![Synthetic implied volatility surface](results/iv_surface.png)

## Research questions

1. Does antithetic Monte Carlo under GBM converge to the Black–Scholes price at the expected sampling-error scale?
2. How do time discretization and simulation uncertainty affect Heston Monte Carlo estimates relative to Fourier inversion?
3. How does price–variance shock correlation change the implied volatility smile?
4. How do computation times differ for the same pricing model and parameter set?

## Reproduce

Python 3.10+; no API credentials or external data needed. In the project root, create and activate a virtual environment (Windows PowerShell):

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -e ".[notebook]"
    python -m unittest discover -s tests -v
    python run_research.py

On Linux/macOS use `source .venv/bin/activate`. To run without Jupyter or Plotly, install with `python -m pip install -e .` instead. Open `notebooks/research_lab.ipynb` in VS Code or Jupyter with the installed environment selected. The notebook uses the generated CSVs and lets you change model parameters.

## Methods and design

| Method | Model | Numerical approach |
|---|---|---|
| Black–Scholes | GBM | Analytical call/put and Greeks |
| Monte Carlo | GBM | Exact lognormal terminal simulation, antithetic pairs |
| Monte Carlo | Heston | Full-truncation Euler variance, log-Euler spot, antithetic pairs |
| Fourier inversion | Heston | Characteristic function with P1/P2 quadrature |
| Implied volatility | Any valid European price | Brent root finding under Black–Scholes bounds |

All pricing uses a risk-neutral drift of r − q, constant rates, and continuous dividend yield. Both MC methods calculate standard errors from independent **pair averages**, not the individual antithetic paths. GBM simulation has no time-discretization bias for this European payoff. Heston simulation does, and its confidence interval only addresses sampling error.

File structure:

- `src/quantpricing/models.py`: validated model inputs, pricing, risk sensitivities and numerical routines.
- `tests/test_models.py`: 10 automated checks for benchmark prices, put-call parity, bounds, Greeks, inversion, characteristic-function moments, constant-variance limit and Monte Carlo consistency.
- `run_research.py`: seeded experiments, CSV results and figures.
- `notebooks/research_lab.ipynb`: interactive notebook for parameter exploration.
- `results/`: actual generated outputs and logs.

## Baseline experiment

Synthetic parameters: S=100, K=100, T=1 year, r=3%, q=1%, GBM sigma=20%; Heston v0=0.04, theta=0.04, kappa=2, xi=0.30, rho=−0.70.

| Model | Method | Price | Sampling SE | Absolute difference from same-model reference |
|---|---|---:|---:|---:|
| GBM | Black–Scholes | 8.827321 | — | — |
| GBM | Monte Carlo, 100k paths | 8.841368 | 0.033170 | 0.014047 |
| Heston | Fourier inversion | 8.599588 | — | — |
| Heston | Monte Carlo, 100k paths, 252 steps | 8.626866 | 0.023420 | 0.027278 |

The MC results are consistent with their corresponding reference at this baseline. Comparing Heston with Black–Scholes directly measures a **model difference**, not numerical error.

### Experiment 1: GBM Monte Carlo convergence

![GBM convergence](results/gbm_convergence.png)

Across 12 independent seeds per path count, RMSE fell from 0.21848 at 2,000 paths to 0.01874 at 200,000 paths. This is broadly consistent with the inverse-square-root rate. Empirical confidence-interval coverage is noisy with just 12 trials; the study is not a rigorous coverage calibration.

### Experiment 2: Heston discretization

![Heston convergence](results/heston_convergence.png)

At each time grid, four independent 40,000-path simulations were compared with the Fourier reference. Errors are not monotonic because sampling variability remains substantial. Finer time grids increase the computational burden, and this experiment does not identify a precise discretization convergence order. The separate cutoff experiment in `fourier_cutoff.csv` checks finite-integration sensitivity. Timings in `benchmark.csv` are an illustrative single-run measurement on one machine, not a general speed guarantee.

### Experiment 3: Model-implied volatility

![Model implied smiles](results/smiles.png)

For each strike and maturity, Heston prices were inverted through Black–Scholes. The scenarios change only the price–variance correlation rho (−0.7, 0, +0.7). The resulting skew changes direction as correlation changes while the Black–Scholes baseline has flat input volatility. These are **synthetic, model-generated option prices**, not a fit to a real option chain.

## Limitations and next steps

- European vanilla options only; no early exercise, discrete dividends, stochastic interest rates, or market frictions.
- Fourier integration uses a finite cutoff and a restricted parameter regime; extreme strikes, very short maturities and difficult parameter sets require more robust inversion and independent validation.
- Heston MC uses a first-order time-grid scheme. Quadratic-exponential or exact variance sampling could improve performance.
- Implied-volatility roots near arbitrage bounds are ill-conditioned. No extrapolation or arbitrage-free surface interpolation is claimed.
- No market-data calibration, C++ acceleration, live trading, or hedging backtest is implemented.
- The benchmark includes a limited synthetic set of scenarios; results do not demonstrate profitability or predictive performance.

## Mathematical references for further study

- Black & Scholes (1973), *The Pricing of Options and Corporate Liabilities*.
- Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*.
- Lord, Koekkoek & van Dijk (2010), *A Comparison of Biased Simulation Schemes for Stochastic Volatility Models*.

This is a learning/research implementation, not production pricing infrastructure.

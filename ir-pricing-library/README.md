# ir-pricing-library

A production-inspired **Interest Rate Derivatives Pricing Library** in Python, modelling the analytics infrastructure used by an IR Quant at a major rates desk.

---

## What this models

| Module | Desk context |
|--------|-------------|
| `ir_lib/curves/` | Rates trading: dual-curve bootstrap that every front-office system runs on settle + 1 |
| `ir_lib/models/sabr.py` | Vol desk: SABR calibration to the broker-quoted swaption vol surface |
| `ir_lib/models/hull_white.py` | Structured products: HW1F is the workhorse for callable bonds and Bermudan swaptions |
| `ir_lib/products/swap.py` | Linear rates: standard IRS PV and DV01 |
| `ir_lib/products/swaption.py` | Vanilla options: European swaption via Black's formula |
| `ir_lib/products/bermudan_swaption.py` | Exotic desk: Bermudan via Longstaff-Schwartz LSM |

---

## Installation

```bash
git clone <repo>
cd ir-pricing-library
pip install -r requirements.txt
pip install -e .   # optional: editable install
```

---

## Quickstart — Bermudan Swaption in 5 lines

```python
from ir_lib.utils.market_data import SyntheticMarketDataGenerator
from ir_lib.curves.bootstrap import CurveBootstrapper
from ir_lib.models.hull_white import HullWhiteModel, HullWhiteCalibrator
from ir_lib.products.bermudan_swaption import BermudanSwaption
import numpy as np

# 1. Generate synthetic market data
md = SyntheticMarketDataGenerator().generate()

# 2. Bootstrap OIS discount curve
ois = CurveBootstrapper.bootstrap_ois(md.ois_rates, np.array(md.ois_tenors))

# 3. Calibrate Hull-White model to ATM vol surface
calibrator = HullWhiteCalibrator()
a, sigma = calibrator.calibrate_to_atm_vols(
    md.atm_vol_matrix.values,
    np.array([1., 2., 3., 5., 7., 10.]),
    np.array([1., 2., 5., 10.]),
    ois, ois
)
hw = HullWhiteModel(a=a, sigma=sigma, discount_curve=ois)

# 4. Price a 5Y Bermudan Payer Swaption into a 10Y swap
exercise_dates = np.array([1., 2., 3., 4., 5.])
swap_tenors = np.arange(6., 16.)
bermudan = BermudanSwaption(exercise_dates, swap_tenors, strike=0.048)
price, std_err, boundary = bermudan.price_lsm(hw, n_paths=50_000)

print(f"Bermudan Price: {price*10000:.2f}bps  ±{std_err*10000:.2f}bps")
```

---

## Module descriptions

### `ir_lib/utils/market_data.py`
Generates self-consistent synthetic USD rates market data approximating
mid-2024 conditions: upward-sloping SOFR OIS curve anchored near 5.3% at
the short end, ATM swaption vol surface with realistic term structure
(80–120bps normal vol), and a negatively-skewed vol smile at each grid point.

### `ir_lib/curves/`
**`interpolation.py`** — `CubicSplineInterpolator`: natural cubic spline on
log-discount factors.  Interpolating on ln(P) preserves positivity of
discount factors and smooths instantaneous forward rates.

**`bootstrap.py`** — `CurveBootstrapper`: exact iterative bootstrap from
par swap rates.  `YieldCurve` exposes `discount_factor`, `zero_rate`,
`forward_rate`, and `instantaneous_forward`.

### `ir_lib/models/sabr.py`
`SABRModel`: Hagan et al. (2002) normal vol approximation with shifted SABR
for near-zero strikes.  Calibrates (α, ρ, ν) via Nelder-Mead with β fixed.
`VolSurface` stores a (expiry × tenor) grid of calibrated parameters.

### `ir_lib/models/hull_white.py`
`HullWhiteModel`: analytically fit to the initial forward curve via
time-dependent drift θ(t).  Euler-Maruyama MC engine for American/Bermudan
pricing.  `HullWhiteCalibrator` fits (a, σ) to ATM swaption vols.

### `ir_lib/products/swap.py`
`InterestRateSwap`: dual-curve PV (OIS discounting + SOFR projection), par
rate, and DV01 via bump-and-revalue.

### `ir_lib/products/swaption.py`
`EuropeanSwaption`: Bachelier (normal vol) and Black (lognormal) pricing,
SABR vol lookup, and bump-and-revalue Greeks (DV01, vega, gamma).

### `ir_lib/products/bermudan_swaption.py`
`BermudanSwaption`: Longstaff-Schwartz LSM with antithetic variates.
Polynomial regression on r(t) as the single state variable (valid under
HW1F by Markov property).  Returns exercise boundary for inspection.

---

## Running tests

```bash
pytest tests/ -v
```

Expected: all tests pass in ~60–90 seconds (LSM tests with n_paths=10000
take the most time).

---

## Notebooks

| Notebook | Content |
|----------|---------|
| `01_curve_bootstrap.ipynb` | Dual-curve bootstrap walkthrough with plots |
| `02_sabr_calibration.ipynb` | SABR smile calibration and parameter analysis |
| `03_hull_white_engine.ipynb` | HW1F simulation, European MC vs Black, convergence |
| `04_bermudan_swaption.ipynb` | Bermudan LSM pricing, exercise boundary, moneyness |

```bash
jupyter notebook notebooks/
```

---

## Design principles

- **No magic numbers**: all model constants are named at module level
- **Dual-curve throughout**: OIS discounting is never conflated with SOFR projection
- **Numerically robust**: log-DF interpolation, shifted SABR, Taylor fallback for a→0
- **Reproducible**: all MC engines accept a `seed` parameter

"""
Synthetic market data generator for the IR pricing library.

Generates realistic USD interest rate market data calibrated to approximate
2024 market conditions (post-hiking-cycle, inverted-to-flat curve shape).
All data is fully synthetic — no external data source required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ── OIS tenors in years ──────────────────────────────────────────────────────
OIS_TENORS_YEARS: List[float] = [
    1 / 12, 3 / 12, 6 / 12, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0
]

OIS_TENOR_LABELS: List[str] = [
    "1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"
]

# Swaption grid dimensions
SWAPTION_EXPIRY_YEARS: List[float] = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0]
SWAPTION_TENOR_YEARS: List[float] = [1.0, 2.0, 5.0, 10.0]
SWAPTION_EXPIRY_LABELS: List[str] = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
SWAPTION_TENOR_LABELS: List[str] = ["1Y", "2Y", "5Y", "10Y"]

# Strike spreads (basis points) relative to ATM
STRIKE_SPREADS_BPS: List[int] = [-200, -100, -50, 0, 50, 100, 200]


@dataclass
class MarketData:
    """Container for all synthetic market data.

    Parameters
    ----------
    ois_tenors : list of float
        OIS swap tenors in years.
    ois_rates : np.ndarray
        Par OIS swap rates (decimal, e.g. 0.0475 = 4.75%).
    sofr_tenors : list of float
        SOFR swap tenors in years.
    sofr_rates : np.ndarray
        Par SOFR-linked swap rates (decimal).
    atm_vol_matrix : pd.DataFrame
        Normal (basis-point) ATM vol matrix, index=expiry labels, cols=tenor labels.
        Units: decimal (0.0090 = 90 bps/year).
    smile_data : dict
        Keys are (expiry_label, tenor_label) tuples.
        Values are dict with 'atm_rate', 'strike_spreads_bps', 'normal_vols'.
    """

    ois_tenors: List[float]
    ois_rates: np.ndarray
    sofr_tenors: List[float]
    sofr_rates: np.ndarray
    atm_vol_matrix: pd.DataFrame
    smile_data: Dict[Tuple[str, str], dict]


class SyntheticMarketDataGenerator:
    """Generates internally consistent synthetic USD interest rate market data.

    The generated data approximates conditions in the USD rates market circa
    mid-2024: short rates near 5%, gradual normalization of the curve, and
    swaption vols elevated by rate uncertainty.

    All randomness is seeded so results are reproducible across sessions.
    """

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)

    # ── OIS swap rates ────────────────────────────────────────────────────────

    def _build_ois_rates(self) -> np.ndarray:
        """Construct a realistic upward-sloping OIS curve.

        Short end anchored near 5.3% (SOFR effective rate), long end
        converging toward 4.5% as market prices in gradual Fed easing.
        A small convexity bump at the 2Y–5Y sector captures common
        curve dynamics.
        """
        # Base curve: short end high, gradual normalization
        base = np.array([
            5.30,  # 1M  — pegged near SOFR effective
            5.28,  # 3M
            5.20,  # 6M
            5.05,  # 1Y
            4.80,  # 2Y  — pricing in ~100bp of cuts over 2Y
            4.70,  # 3Y
            4.65,  # 5Y
            4.68,  # 7Y  — slight belly richness
            4.75,  # 10Y
            4.85,  # 15Y — term premium pickup
            4.90,  # 20Y
            4.88,  # 30Y — slight inversion at very long end
        ]) / 100.0

        # Add small noise to avoid perfectly smooth test data
        noise = self._rng.normal(0, 0.0002, size=len(base))
        return np.clip(base + noise, 0.001, 0.20)

    # ── SOFR projection rates ─────────────────────────────────────────────────

    def _build_sofr_rates(self, ois_rates: np.ndarray) -> np.ndarray:
        """SOFR-linked swap rates sit slightly above OIS (credit/basis spread).

        In the post-LIBOR world, SOFR swaps and OIS swaps are both overnight
        index swaps referencing the same index, so the spread here is purely
        a model choice to demonstrate dual-curve infrastructure.  We apply a
        small tenor-dependent basis (1–3 bps) to create a separate projection
        curve.
        """
        basis = np.array([
            0.5, 1.0, 1.5, 2.0, 2.5, 2.5, 2.5, 2.5, 2.5, 2.0, 2.0, 1.5
        ]) / 10000.0  # 0.5–2.5 bps
        noise = self._rng.normal(0, 0.00005, size=len(ois_rates))
        return np.clip(ois_rates + basis + noise, 0.001, 0.20)

    # ── ATM vol matrix ────────────────────────────────────────────────────────

    def _build_atm_vols(self) -> pd.DataFrame:
        """Build ATM swaption normal vol matrix (decimal bps/year units).

        Normal vols (not Black/lognormal) are standard for USD swaption markets.
        Term structure: shorter expiry → higher vol (front of the curve more
        uncertain in a hiking/cutting cycle).  Tenor structure: longer swap tenor
        → modestly higher vol (more rate uncertainty to maturity).

        Returns
        -------
        pd.DataFrame
            Shape (n_expiries, n_tenors).  Values in decimal;
            e.g. 0.0100 = 100 bps normal vol.
        """
        # Base vol surface (bps)
        # Rows: expiry [1Y, 2Y, 3Y, 5Y, 7Y, 10Y]
        # Cols: swap tenor [1Y, 2Y, 5Y, 10Y]
        base_bps = np.array([
            [120, 115, 110, 105],  # 1Y expiry — highest vol, front uncertainty
            [112, 108, 104,  99],  # 2Y
            [105, 101,  97,  93],  # 3Y
            [ 95,  92,  89,  86],  # 5Y
            [ 88,  86,  84,  81],  # 7Y
            [ 82,  80,  79,  78],  # 10Y
        ], dtype=float)

        noise = self._rng.normal(0, 0.5, size=base_bps.shape)
        raw = base_bps + noise

        return pd.DataFrame(
            raw / 10000.0,
            index=SWAPTION_EXPIRY_LABELS,
            columns=SWAPTION_TENOR_LABELS,
        )

    # ── Vol smile data ────────────────────────────────────────────────────────

    def _smile_vol(
        self,
        atm_vol: float,
        atm_rate: float,
        strike_spreads_bps: List[int],
        expiry: float,
        tenor: float,
    ) -> np.ndarray:
        """Generate a SABR-like skewed vol smile.

        Stylized facts:
        - Negative skew (low-strike vol > ATM vol): reflects demand for
          receiver swaptions as a hedge against falling rates.
        - Skew steepens for longer expiries (more terminal rate uncertainty).
        - Wings are fatter for shorter expiries (front-end gamma).

        Parameters
        ----------
        atm_vol : float
            ATM normal vol in decimal.
        atm_rate : float
            ATM forward swap rate in decimal.
        strike_spreads_bps : list of int
            Strike offsets from ATM in basis points.
        expiry : float
            Option expiry in years.
        tenor : float
            Underlying swap tenor in years.

        Returns
        -------
        np.ndarray
            Normal vols at each strike, same length as strike_spreads_bps.
        """
        spreads = np.array(strike_spreads_bps, dtype=float) / 10000.0
        strikes = atm_rate + spreads

        # Skew increases with expiry (longer expiries have steeper skew)
        skew = -0.15 - 0.01 * expiry  # negative → lower-strike vols are higher
        # Curvature (smile convexity) decreases with expiry
        curvature = 0.8 / (1 + 0.5 * expiry)

        # Moneyness relative to the forward rate (not normalised by vol).
        # Using m = spread/F keeps |m| ≤ ~0.5 for ±200bps at typical rates,
        # which prevents the quadratic formula from generating unrealistically
        # large wing vols when atm_vol << |spread|.
        m = spreads / max(atm_rate, 1e-4)

        vols = atm_vol * (1.0 + skew * m + curvature * m**2)

        # Small noise for realism
        noise = self._rng.normal(0, 0.00005, size=len(vols))
        return np.clip(vols + noise, 0.001, 0.50)

    def _build_smile_data(
        self,
        atm_matrix: pd.DataFrame,
        ois_rates: np.ndarray,
    ) -> Dict[Tuple[str, str], dict]:
        """Build smile data for each (expiry, tenor) cell of the vol surface."""
        smile_data: Dict[Tuple[str, str], dict] = {}

        # Approximate ATM forward swap rate for each (expiry, tenor) pair
        # by linearly interpolating the OIS curve — good enough for data gen
        ois_interp = np.interp(
            SWAPTION_EXPIRY_YEARS, OIS_TENORS_YEARS, ois_rates
        )

        for i, (exp_label, exp_year) in enumerate(
            zip(SWAPTION_EXPIRY_LABELS, SWAPTION_EXPIRY_YEARS)
        ):
            for j, (ten_label, ten_year) in enumerate(
                zip(SWAPTION_TENOR_LABELS, SWAPTION_TENOR_YEARS)
            ):
                atm_vol = float(atm_matrix.loc[exp_label, ten_label])
                atm_rate = float(ois_interp[i])  # approx fwd rate from OIS
                vols = self._smile_vol(
                    atm_vol, atm_rate, STRIKE_SPREADS_BPS, exp_year, ten_year
                )
                smile_data[(exp_label, ten_label)] = {
                    "atm_rate": atm_rate,
                    "strike_spreads_bps": STRIKE_SPREADS_BPS,
                    "normal_vols": vols,
                    "expiry_years": exp_year,
                    "tenor_years": ten_year,
                }

        return smile_data

    # ── Public factory ────────────────────────────────────────────────────────

    def generate(self) -> MarketData:
        """Generate and return a complete MarketData snapshot.

        Returns
        -------
        MarketData
            Fully populated market data container ready for curve bootstrap
            and model calibration.
        """
        ois_rates = self._build_ois_rates()
        sofr_rates = self._build_sofr_rates(ois_rates)
        atm_vols = self._build_atm_vols()
        smile_data = self._build_smile_data(atm_vols, ois_rates)

        return MarketData(
            ois_tenors=OIS_TENORS_YEARS,
            ois_rates=ois_rates,
            sofr_tenors=OIS_TENORS_YEARS,
            sofr_rates=sofr_rates,
            atm_vol_matrix=atm_vols,
            smile_data=smile_data,
        )

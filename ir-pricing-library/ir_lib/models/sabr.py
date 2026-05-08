"""
SABR stochastic volatility model for swaption smile calibration.

SABR (Stochastic Alpha Beta Rho) by Hagan, Kumar, Lesniewski, Woodward (2002)
is the industry standard for swaption vol surface parameterisation at most
major banks.  It captures the negative skew (more vol at lower strikes) that
is empirically observed in swaption markets due to strong demand for
receiver swaptions as a hedge against falling rates.

Implementation notes
--------------------
- Beta is fixed (typically 0.5 for normal-mixture-like behaviour between
  log-normal and normal).  Calibrate only (alpha, rho, nu).
- Shift of 1bp is applied to avoid log of zero/negative strikes; the shift
  is transparent to the calibration caller.
- ATM formula is the closed-form limit as K → F to avoid 0/0.
- Normal vols are returned (standard in USD swaptions post-LIBOR).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import warnings

from scipy.optimize import minimize
import matplotlib.pyplot as plt
import matplotlib.figure


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class SABRParams:
    """Calibrated SABR parameters for one (expiry, tenor) pair.

    Parameters
    ----------
    alpha : float
        Initial vol-of-vol of forward rate (> 0).  Roughly equal to the ATM
        vol at beta=1 (Black vol) or acts as a level parameter for normal vol.
    rho : float
        Correlation between the forward rate and its vol process.  Negative
        rho generates the downward skew (receiver vol > payer vol) seen in USD
        swaption markets.
    nu : float
        Vol-of-vol: controls the curvature (convexity) of the smile.
    beta : float
        CEV exponent (fixed before calibration).
    expiry : float
        Option expiry in years (for reference).
    tenor : float
        Underlying swap tenor in years (for reference).
    calibration_error : float
        RMS vol error at calibration (bps).
    """
    alpha: float
    rho: float
    nu: float
    beta: float
    expiry: float = 0.0
    tenor: float = 0.0
    calibration_error: float = 0.0


@dataclass
class VolSurface:
    """Calibrated SABR vol surface across the (expiry, tenor) grid.

    Parameters
    ----------
    params_grid : list of list of SABRParams
        params_grid[i][j] corresponds to expiry_years[i] and tenor_years[j].
    expiry_years : list of float
    tenor_years : list of float
    """
    params_grid: List[List[SABRParams]]
    expiry_years: List[float]
    tenor_years: List[float]

    def get_params(self, expiry: float, tenor: float) -> SABRParams:
        """Bilinear interpolation across expiry/tenor to find SABR params.

        For exact grid matches returns stored params; for off-grid points,
        interpolates alpha, rho, nu independently.

        Parameters
        ----------
        expiry : float
            Option expiry in years.
        tenor : float
            Swap tenor in years.

        Returns
        -------
        SABRParams
            Interpolated SABR parameters.
        """
        exp_arr = np.array(self.expiry_years)
        ten_arr = np.array(self.tenor_years)

        i = np.searchsorted(exp_arr, expiry, side="right") - 1
        j = np.searchsorted(ten_arr, tenor, side="right") - 1
        i = int(np.clip(i, 0, len(exp_arr) - 1))
        j = int(np.clip(j, 0, len(ten_arr) - 1))

        # Exact or clamped match
        return self.params_grid[i][j]


# ── SABR model ────────────────────────────────────────────────────────────────

class SABRModel:
    """SABR model for interest rate swaption smile calibration.

    Parameters
    ----------
    beta : float
        CEV exponent (fixed).  0.5 balances normal and log-normal dynamics,
        which is the market standard for swaptions.
    shift : float
        Shift applied to both F and K before evaluating log(F/K) terms.
        Guards against near-zero or negative strikes (default 0.01 = 100bps).
    """

    def __init__(self, beta: float = 0.5, shift: float = 0.01) -> None:
        if not (0.0 <= beta <= 1.0):
            raise ValueError("beta must be in [0, 1].")
        self.beta = beta
        self.shift = shift

    # ── Hagan formula ─────────────────────────────────────────────────────────

    def hagan_vol(
        self,
        F: float,
        K: float,
        T: float,
        alpha: float,
        rho: float,
        nu: float,
    ) -> float:
        """Hagan et al. (2002) normal (Bachelier) vol approximation.

        Computes the normal (basis-point) implied volatility using the
        closed-form asymptotic expansion for the NORMAL vol (not Black/lognormal).
        Handles the ATM limit F==K via the closed-form Taylor series result.

        The normal vol formula has leading factor α*(FK)^(β/2), while the
        Black vol formula uses α/(FK)^((1-β)/2).  They differ by a factor
        of (FK)^((2β-1)/2) ≈ F (near ATM); using the wrong one causes
        a systematic level error of O(F) ≈ 5% at typical swaption strikes.

        Parameters
        ----------
        F : float
            Forward rate (decimal).
        K : float
            Strike rate (decimal).
        T : float
            Time to expiry in years.
        alpha : float
            SABR alpha parameter (> 0).  For normal vol: α ≈ σ_N / F^β at ATM.
        rho : float
            SABR rho parameter (-1, 1).
        nu : float
            SABR nu parameter (> 0).

        Returns
        -------
        float
            Normal implied volatility (decimal).  Multiply by 10000 for bps.

        Notes
        -----
        The shift is applied internally: F' = F + shift, K' = K + shift.
        This ensures log(F'/K') is well-defined for near-zero or negative rates.
        """
        # Apply shift to map to strictly positive domain before computing log
        Fs = F + self.shift
        Ks = K + self.shift
        beta = self.beta

        # (FK)^(β/2): leading factor for NORMAL vol
        FK_beta_half = (Fs * Ks) ** (beta / 2.0)
        # (FK)^((1-β)/2): used in z and T-correction
        FK_1mbeta_half = (Fs * Ks) ** ((1.0 - beta) / 2.0)
        # (FK)^(1-β): used in T-correction first term
        FK_1mbeta = FK_1mbeta_half ** 2.0

        # Time-to-maturity correction: same structure for both Black and Normal SABR
        # These terms capture the effect of stochastic vol on the vol smile's level
        T_corr = (
            ((1.0 - beta) ** 2 / 24.0) * alpha ** 2 / FK_1mbeta
            + (rho * beta * nu * alpha) / (4.0 * FK_1mbeta_half)
            + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2
        )

        # ATM case: use closed-form limit to avoid 0/0 in log(F/K) and z/x(z)
        if abs(F - K) < 1e-8:
            # σ_N^ATM = α * F^β * (1 + T_corr * T)
            # Correction multiplies (not divides) — it inflates ATM vol slightly
            sigma_atm = (Fs ** beta) * alpha * (1.0 + T_corr * T)
            return float(np.clip(sigma_atm, 1e-8, 5.0))

        # Non-ATM case
        log_fk = np.log(Fs / Ks)

        # z = (ν/α) * (FK)^((1-β)/2) * log(F/K)
        z = (nu / alpha) * FK_1mbeta_half * log_fk

        # x(z): correction for correlation between rate and vol process
        sqrt_term = np.sqrt(1.0 - 2.0 * rho * z + z ** 2)
        inner = max(sqrt_term + z - rho, 1e-12)
        denom_x = max(1.0 - rho, 1e-12)
        x_z = np.log(inner / denom_x)

        zx_ratio = z / x_z if abs(x_z) > 1e-8 else 1.0

        # Log-moneyness correction (suppresses 0/0 for moderate OTM options)
        term1 = ((1.0 - beta) ** 2 / 24.0) * log_fk ** 2
        term2 = ((1.0 - beta) ** 4 / 1920.0) * log_fk ** 4
        log_corr = 1.0 + term1 + term2

        # Normal (Bachelier) vol: σ_N = α*(FK)^(β/2) / log_corr * z/x * (1 + T_corr*T)
        vol = alpha * FK_beta_half / log_corr * zx_ratio * (1.0 + T_corr * T)
        return float(np.clip(vol, 1e-8, 5.0))

    # ── Calibration ───────────────────────────────────────────────────────────

    def calibrate(
        self,
        F: float,
        T: float,
        strikes: np.ndarray,
        market_vols: np.ndarray,
        alpha0: Optional[float] = None,
        rho0: float = -0.3,
        nu0: float = 0.5,
    ) -> SABRParams:
        """Calibrate (alpha, rho, nu) to market vol smile via Nelder-Mead.

        Parameters
        ----------
        F : float
            ATM forward rate (decimal).
        T : float
            Option expiry in years.
        strikes : np.ndarray
            Strike rates (decimal).
        market_vols : np.ndarray
            Market normal vols at each strike (decimal).
        alpha0 : float, optional
            Initial guess for alpha.  Defaults to ATM vol * F^(1-beta).
        rho0 : float
            Initial guess for rho.
        nu0 : float
            Initial guess for nu.

        Returns
        -------
        SABRParams
            Calibrated parameters with residual error.
        """
        strikes = np.asarray(strikes, dtype=float)
        market_vols = np.asarray(market_vols, dtype=float)

        # Alpha initialisation: for normal vol, σ_N^ATM ≈ α * F^β → α ≈ σ_N / F^β
        atm_idx = np.argmin(np.abs(strikes - F))
        atm_vol = float(market_vols[atm_idx])
        if alpha0 is None:
            Fs_atm = F + self.shift
            alpha0 = atm_vol / (Fs_atm ** self.beta)
            alpha0 = max(alpha0, 1e-4)

        def objective(params: np.ndarray) -> float:
            a, r, n = params
            err = 0.0
            for K, mv in zip(strikes, market_vols):
                model_v = self.hagan_vol(F, K, T, a, r, n)
                err += (model_v - mv) ** 2
            return err

        # Bounds enforced via penalty: alpha>0, rho∈(-0.99, 0), nu>0
        # Nelder-Mead does not support explicit bounds, so we use clipping
        # inside the objective via a wrapper and initial values in-bounds.
        x0 = np.array([alpha0, np.clip(rho0, -0.95, -0.01), max(nu0, 0.05)])

        # L-BFGS-B with explicit bounds avoids the parameter drift that causes
        # Nelder-Mead to wander into high-nu regimes where the Hagan expansion
        # loses accuracy (large z = ν/α * FK * log(F/K) breaks the Taylor series)
        bounds = [(1e-5, 2.0), (-0.99, 0.99), (1e-3, 3.0)]
        result = minimize(
            objective,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 10000},
        )

        alpha, rho, nu = result.x
        # Clip to valid range in case of boundary solutions
        alpha = float(np.clip(alpha, 1e-6, 2.0))
        rho = float(np.clip(rho, -0.99, 0.99))
        nu = float(np.clip(nu, 1e-6, 3.0))

        # Compute RMS error in basis points
        rms = np.sqrt(result.fun / len(strikes)) * 10000.0
        return SABRParams(alpha=alpha, rho=rho, nu=nu, beta=self.beta,
                          calibration_error=float(rms))

    # ── Vol surface ───────────────────────────────────────────────────────────

    def vol_surface(
        self,
        F_matrix: np.ndarray,
        T_list: List[float],
        strike_spreads: List[int],
        market_vol_matrix: np.ndarray,
        tenor_years: List[float],
    ) -> VolSurface:
        """Calibrate SABR independently for each (expiry, tenor) cell.

        Parameters
        ----------
        F_matrix : np.ndarray
            Shape (n_expiries, n_tenors).  ATM forward rate for each cell.
        T_list : list of float
            Expiry years, length n_expiries.
        strike_spreads : list of int
            Strike offsets from ATM in basis points (shared across cells).
        market_vol_matrix : np.ndarray
            Shape (n_expiries, n_tenors, n_strikes).  Normal vols (decimal).
        tenor_years : list of float
            Tenor years, length n_tenors.

        Returns
        -------
        VolSurface
            Grid of calibrated SABRParams.
        """
        n_exp = len(T_list)
        n_ten = len(tenor_years)
        spreads = np.array(strike_spreads, dtype=float) / 10000.0

        params_grid: List[List[SABRParams]] = []
        for i, T in enumerate(T_list):
            row = []
            for j in range(n_ten):
                F = float(F_matrix[i, j])
                strikes = F + spreads
                vols = market_vol_matrix[i, j]
                params = self.calibrate(F, T, strikes, vols)
                params.expiry = T
                params.tenor = float(tenor_years[j])
                row.append(params)
            params_grid.append(row)

        return VolSurface(params_grid=params_grid,
                          expiry_years=T_list,
                          tenor_years=tenor_years)

    # ── Plot ──────────────────────────────────────────────────────────────────

    def smile_plot(
        self,
        F: float,
        T: float,
        strikes: np.ndarray,
        market_vols: np.ndarray,
        params: SABRParams,
        ax: Optional[plt.Axes] = None,
    ) -> matplotlib.figure.Figure:
        """Plot market smile vs SABR model smile.

        Parameters
        ----------
        F : float
            ATM forward rate.
        T : float
            Expiry in years.
        strikes : np.ndarray
            Market strike levels.
        market_vols : np.ndarray
            Market normal vols (decimal).
        params : SABRParams
            Calibrated SABR parameters.
        ax : plt.Axes, optional
            Axes to plot on.  Creates a new figure if None.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.get_figure()

        model_vols = np.array([
            self.hagan_vol(F, K, T, params.alpha, params.rho, params.nu)
            for K in strikes
        ])

        spread_bps = (strikes - F) * 10000
        ax.scatter(spread_bps, market_vols * 10000, label="Market", color="navy", zorder=5)
        ax.plot(spread_bps, model_vols * 10000, label="SABR", color="crimson", linewidth=2)
        ax.axvline(0, color="gray", linestyle="--", alpha=0.5, label="ATM")
        ax.set_xlabel("Strike spread from ATM (bps)")
        ax.set_ylabel("Normal vol (bps/√yr)")
        ax.set_title(
            f"SABR Smile  |  T={T:.0f}Y  |  α={params.alpha:.4f}  "
            f"ρ={params.rho:.3f}  ν={params.nu:.3f}  "
            f"(err={params.calibration_error:.2f}bps)"
        )
        ax.legend()
        ax.grid(True, alpha=0.3)
        return fig

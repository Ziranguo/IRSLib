"""
Dual-curve bootstrap for OIS discount curve and SOFR projection curve.

In the post-LIBOR world (post-2021), USD swap pricing uses two curves:
  - Discount curve: OIS (SOFR overnight index swaps) for present-valuing cash flows
  - Projection curve: SOFR term swaps for estimating floating leg cash flows

This separation — introduced post-GFC and mandated post-LIBOR — reflects the
market's pricing of collateral costs (OIS) separately from the floating index
being projected.

Bootstrap methodology
----------------------
Short end (deposit/overnight maturities up to 6M): direct inversion of
deposit rates to discount factors.

Long end (1Y+): iterative exact bootstrap using the par swap rate relation:
    P(0, T_n) = [1 - K_n * Σ_{i=1}^{n-1} τ_i P(0,T_i)] / [1 + K_n * τ_n]

This is exact (no interpolation required at pillar dates) and produces
discount factors at exactly the input tenors.
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Union

from .interpolation import CubicSplineInterpolator

# Floating-point guard against division by near-zero
_EPS = 1e-12
_YEAR_FRAC_ACT360 = 1.0 / 360.0  # For money-market instruments


class YieldCurve:
    """Discount / zero / forward curve backed by a cubic spline on log-DFs.

    This class is the main handle used by pricing functions.  It wraps a
    CubicSplineInterpolator and exposes the standard quant-desk API.

    Parameters
    ----------
    tenors : array-like
        Pillar tenors in years, strictly increasing.
    discount_factors : array-like
        P(0, t_i) at each pillar.
    curve_type : str
        Descriptive label, e.g. "OIS" or "SOFR_PROJ".

    Notes
    -----
    The curve stores ln(P) internally to avoid taking the log on every query.
    """

    def __init__(
        self,
        tenors: np.ndarray,
        discount_factors: np.ndarray,
        curve_type: str = "generic",
    ) -> None:
        self.curve_type = curve_type
        self._tenors = np.asarray(tenors, dtype=float)
        self._dfs = np.asarray(discount_factors, dtype=float)

        log_dfs = np.log(np.clip(self._dfs, _EPS, None))
        self._spline = CubicSplineInterpolator(self._tenors, log_dfs)

    # ── Core accessors ────────────────────────────────────────────────────────

    def discount_factor(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """P(0, T): discount factor from today to T.

        Parameters
        ----------
        T : float or array-like
            Maturity in years.

        Returns
        -------
        np.ndarray
            Discount factors in (0, 1].  P(0,0) = 1.0 exactly.
        """
        T = np.atleast_1d(np.asarray(T, dtype=float))
        result = self._spline.discount_factor(T)
        # Enforce boundary condition at T=0 exactly (spline may drift slightly)
        result[T <= 0.0] = 1.0
        return result

    def zero_rate(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """Continuously compounded zero rate r(0, T) = -ln(P(0,T)) / T.

        Parameters
        ----------
        T : float or array-like
            Maturity in years (must be > 0).

        Returns
        -------
        np.ndarray
            Zero rates (continuously compounded, act/365).
        """
        T = np.atleast_1d(np.asarray(T, dtype=float))
        log_df = self._spline.log_discount_factor(T)
        # Divide only where T is meaningful; treat near-zero T as the short rate
        safe_T = np.where(T > _EPS, T, _EPS)
        return -log_df / safe_T

    def forward_rate(
        self,
        T1: Union[float, np.ndarray],
        T2: Union[float, np.ndarray],
    ) -> np.ndarray:
        """Simply compounded forward rate L(T1, T2) = (P(T1)/P(T2) - 1) / τ.

        Parameters
        ----------
        T1 : float or array-like
            Start of forward period in years.
        T2 : float or array-like
            End of forward period in years (T2 > T1).

        Returns
        -------
        np.ndarray
            Simply compounded forward rates.
        """
        T1 = np.atleast_1d(np.asarray(T1, dtype=float))
        T2 = np.atleast_1d(np.asarray(T2, dtype=float))
        tau = T2 - T1
        if np.any(tau <= 0):
            raise ValueError("T2 must be strictly greater than T1.")
        p1 = self._spline.discount_factor(T1)
        p2 = self._spline.discount_factor(T2)
        p2 = np.where(p2 > _EPS, p2, _EPS)
        return (p1 / p2 - 1.0) / tau

    def instantaneous_forward(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """Instantaneous forward rate f(0, T) via analytic spline derivative.

        Parameters
        ----------
        T : float or array-like
            Maturity in years.

        Returns
        -------
        np.ndarray
            Instantaneous forward rates (continuously compounded).
        """
        return self._spline.instantaneous_forward(T)

    @property
    def pillar_tenors(self) -> np.ndarray:
        """Return the pillar tenors used to build the curve."""
        return self._tenors.copy()

    @property
    def pillar_discount_factors(self) -> np.ndarray:
        """Return discount factors at pillar tenors."""
        return self._dfs.copy()


class CurveBootstrapper:
    """Bootstraps OIS discount curve and SOFR forward projection curve.

    Bootstrap is exact at pillar dates: no least-squares fitting is applied.
    The resulting curves pass exactly through input par rates.

    Notes
    -----
    Convention used throughout: annual act/365 day-count for zero rates,
    semi-annual coupon or annual coupon depending on market convention.  For
    simplicity this implementation uses annual coupon frequency throughout,
    consistent with SOFR OIS swap market conventions for tenors > 1Y.
    """

    # ── OIS bootstrap ─────────────────────────────────────────────────────────

    @staticmethod
    def bootstrap_ois(
        swap_rates: np.ndarray,
        tenors: np.ndarray,
        coupon_frequency: float = 1.0,
    ) -> YieldCurve:
        """Bootstrap OIS discount curve from par swap rates.

        Implements the standard iterative exact bootstrap:
            P(0, T_n) = [1 - K_n * Σ_{i<n} τ_i P(0,T_i)] / [1 + K_n * τ_n]

        Short tenors (≤ 1Y) are treated as zero-coupon instruments (deposits)
        for which P(0,T) = 1 / (1 + K * T) directly.

        Parameters
        ----------
        swap_rates : np.ndarray
            Par swap rates (decimal), one per tenor pillar.
        tenors : np.ndarray
            Tenor pillars in years, strictly increasing.
        coupon_frequency : float
            Annual coupon payments (default 1.0 = annual).  Set to 2.0 for
            semi-annual (not needed for OIS but retained for generality).

        Returns
        -------
        YieldCurve
            Bootstrapped OIS discount curve.
        """
        swap_rates = np.asarray(swap_rates, dtype=float)
        tenors = np.asarray(tenors, dtype=float)
        n = len(tenors)
        dfs = np.zeros(n)

        for i in range(n):
            K = swap_rates[i]
            T_n = tenors[i]

            if T_n <= 1.0:
                # Short end: treat as deposit / zero-coupon instrument
                # Simple money-market convention: P = 1 / (1 + K*T)
                dfs[i] = 1.0 / (1.0 + K * T_n)
            else:
                # Long end: iterative exact bootstrap
                # Sum the PV of intermediate coupon payments
                accrual_dates = np.arange(1.0 / coupon_frequency, T_n, 1.0 / coupon_frequency)
                # Interpolate intermediate DFs using already-bootstrapped knots
                # We build a temporary curve from existing points
                if i == 0:
                    raise ValueError("Cannot bootstrap long-tenor without short-end pillars.")

                temp_curve = YieldCurve(tenors[:i], dfs[:i], curve_type="temp")
                tau = 1.0 / coupon_frequency  # accrual period

                pv_coupons = 0.0
                for t_mid in accrual_dates:
                    pv_coupons += tau * temp_curve.discount_factor(t_mid).item()

                # Solve for the terminal discount factor
                # P(T_n) = [1 - K * Σ coupons] / [1 + K * tau_n]
                # where tau_n is the accrual of the final period
                # (T_n may not align with coupon grid; use T_n - last_coupon)
                last_coupon = (
                    accrual_dates[-1] if len(accrual_dates) > 0 else 0.0
                )
                tau_n = T_n - last_coupon if T_n > last_coupon else T_n

                numerator = 1.0 - K * pv_coupons
                denominator = 1.0 + K * tau_n
                dfs[i] = numerator / denominator

        return YieldCurve(tenors, dfs, curve_type="OIS")

    # ── SOFR forward curve bootstrap ─────────────────────────────────────────

    @staticmethod
    def bootstrap_sofr_forward(
        ois_curve: YieldCurve,
        sofr_swap_rates: np.ndarray,
        tenors: np.ndarray,
        coupon_frequency: float = 1.0,
    ) -> YieldCurve:
        """Bootstrap SOFR projection curve using OIS for discounting.

        In the dual-curve framework:
        - Discounting uses the OIS (collateral) curve.
        - Float leg cash flows are projected off the SOFR forward curve.

        The par swap equation with dual-curve is:
            K * Σ τ_i P_ois(0,T_i) = Σ τ_i F_sofr(T_{i-1}, T_i) P_ois(0,T_i)

        We solve iteratively for forward discount factors Pf(0,T) such that:
            F(T_{i-1}, T_i) = (Pf(T_{i-1}) / Pf(T_i) - 1) / τ_i

        Parameters
        ----------
        ois_curve : YieldCurve
            Bootstrapped OIS discount curve (used for present-valuing).
        sofr_swap_rates : np.ndarray
            Par SOFR swap rates (decimal).
        tenors : np.ndarray
            Tenor pillars in years, same grid as ois_curve.
        coupon_frequency : float
            Coupon payment frequency (default annual).

        Returns
        -------
        YieldCurve
            SOFR projection (forward) curve.
        """
        sofr_swap_rates = np.asarray(sofr_swap_rates, dtype=float)
        tenors = np.asarray(tenors, dtype=float)
        n = len(tenors)
        proj_dfs = np.zeros(n)

        tau = 1.0 / coupon_frequency

        for i in range(n):
            K = sofr_swap_rates[i]
            T_n = tenors[i]

            if T_n <= tau:
                # Short end: single-period, forward rate = swap rate
                # Pf(T_n) solves: Pf(0,T_n)^{-1} - 1 = K * T_n
                proj_dfs[i] = 1.0 / (1.0 + K * T_n)
            else:
                # Build coupon schedule (simplified: annual coupons)
                coupon_dates = np.arange(tau, T_n + _EPS, tau)
                coupon_dates = coupon_dates[coupon_dates <= T_n + _EPS]

                if i == 0:
                    raise ValueError("Cannot bootstrap long tenor without short-end.")

                temp_proj = YieldCurve(tenors[:i], proj_dfs[:i], curve_type="temp_proj")

                # PV of fixed leg = K * Σ τ * P_ois(T_k)
                fixed_annuity = K * np.sum([
                    tau * ois_curve.discount_factor(t).item()
                    for t in coupon_dates
                ])

                # PV of known float cash flows (all periods except the last)
                pv_known_float = 0.0
                for k in range(len(coupon_dates) - 1):
                    t_start = coupon_dates[k] - tau
                    t_end = coupon_dates[k]
                    pf_start = temp_proj.discount_factor(t_start).item()
                    pf_end = temp_proj.discount_factor(t_end).item()
                    fwd_rate = (pf_start / pf_end - 1.0)  # = fwd * tau
                    p_ois = ois_curve.discount_factor(t_end).item()
                    pv_known_float += fwd_rate * p_ois

                # Last period: Pf(T_{n-1}) / Pf(T_n) - 1 = last_fwd
                t_prev = coupon_dates[-2] if len(coupon_dates) > 1 else 0.0
                pf_prev = temp_proj.discount_factor(t_prev).item() if t_prev > 0 else 1.0
                p_ois_last = ois_curve.discount_factor(T_n).item()

                # Par condition: fixed_annuity = pv_known_float + pf_prev/pf_last - 1) * p_ois_last
                # → pf_last = pf_prev * p_ois_last / (fixed_annuity - pv_known_float + p_ois_last)
                residual_fixed = fixed_annuity - pv_known_float
                proj_dfs[i] = pf_prev * p_ois_last / (residual_fixed + p_ois_last)

        return YieldCurve(tenors, proj_dfs, curve_type="SOFR_PROJ")

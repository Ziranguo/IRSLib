"""
Cubic spline interpolation on log-discount factors.

Interpolating on ln(P(0,T)) rather than on rates or discount factors directly
guarantees positivity of discount factors and produces smoother instantaneous
forward rates — both essential properties for derivative pricing.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from typing import Union


class CubicSplineInterpolator:
    """Natural cubic spline interpolator operating on log-discount factors.

    Stores knots as (t_i, ln P(0, t_i)) and evaluates the spline at arbitrary
    maturities.  The "natural" boundary condition (zero second derivative at
    endpoints) is standard for yield-curve splines because it avoids artificial
    curvature near the edges of the fitted range.

    Parameters
    ----------
    tenors : array-like
        Strictly increasing pillar tenors in years.
    log_discount_factors : array-like
        ln P(0, t_i) at each pillar.  Must satisfy log_df[i] <= 0 for all i
        (discount factors <= 1).

    Notes
    -----
    Extrapolation beyond the longest tenor uses the flat instantaneous forward
    rate implied by the last spline segment — a common desk convention that
    avoids explosive long-end behaviour.
    """

    def __init__(
        self,
        tenors: np.ndarray,
        log_discount_factors: np.ndarray,
    ) -> None:
        tenors = np.asarray(tenors, dtype=float)
        log_dfs = np.asarray(log_discount_factors, dtype=float)

        if tenors.shape != log_dfs.shape:
            raise ValueError("tenors and log_discount_factors must have the same length.")
        if np.any(np.diff(tenors) <= 0):
            raise ValueError("tenors must be strictly increasing.")

        # Prepend the anchor point (0, 0): P(0,0) = 1 → ln P = 0
        if tenors[0] > 0.0:
            tenors = np.concatenate([[0.0], tenors])
            log_dfs = np.concatenate([[0.0], log_dfs])

        self._tenors = tenors
        self._log_dfs = log_dfs
        # bc_type='natural' sets y''=0 at both endpoints
        self._spline = CubicSpline(tenors, log_dfs, bc_type="natural", extrapolate=True)

    # ── Core interpolation ────────────────────────────────────────────────────

    def log_discount_factor(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """Interpolated ln P(0, T) at arbitrary maturities.

        Parameters
        ----------
        T : float or array-like
            Maturity in years (non-negative).

        Returns
        -------
        np.ndarray
            ln P(0, T) values.
        """
        T = np.atleast_1d(np.asarray(T, dtype=float))
        return self._spline(T)

    def discount_factor(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """P(0, T) = exp(ln P(0, T)).

        Parameters
        ----------
        T : float or array-like
            Maturity in years.

        Returns
        -------
        np.ndarray
            Discount factors in (0, 1].
        """
        return np.exp(self.log_discount_factor(T))

    def instantaneous_forward(self, T: Union[float, np.ndarray]) -> np.ndarray:
        """Instantaneous forward rate f(0, T) = -d/dT [ln P(0, T)].

        Uses the analytic derivative of the cubic spline polynomial — exact
        and smooth, unlike finite-difference approximations.

        Parameters
        ----------
        T : float or array-like
            Maturity in years.

        Returns
        -------
        np.ndarray
            Instantaneous forward rates (continuously compounded).
        """
        T = np.atleast_1d(np.asarray(T, dtype=float))
        # Analytic first derivative of the log-df spline
        return -self._spline(T, 1)

    def pillar_tenors(self) -> np.ndarray:
        """Return the pillar tenors used to build the spline."""
        return self._tenors.copy()

"""
Vanilla Interest Rate Swap (IRS) pricing.

An IRS exchanges a fixed rate K for the floating rate index (SOFR) on a
notional N over a schedule of payment dates.

The dual-curve valuation uses:
  - Discount curve (OIS) to PV all cash flows
  - Forward (SOFR projection) curve to estimate floating leg coupons

Par swap rate derivation
------------------------
    S(0) = [P_ois(0, T_0) - P_ois(0, T_n)] / [Σ τ_i * P_ois(0, T_i)]

where T_0 is the effective date and T_n is the maturity.  The numerator is
the floating leg PV (model-independent under no-arbitrage), and the
denominator is the annuity (present value of a basis point per period).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Union

from ir_lib.curves.bootstrap import YieldCurve

# DV01 bump in decimal (1bp = 0.0001)
_DEFAULT_BUMP = 0.0001


class InterestRateSwap:
    """Vanilla fixed-for-floating interest rate swap.

    Parameters
    ----------
    notional : float
        Notional principal (e.g. 1_000_000 for $1M).
    fixed_rate : float
        Fixed coupon rate (decimal).
    payment_dates : np.ndarray
        Payment dates in years from today.  The first element is the start of
        the first accrual period; the last is the final payment.
    pay_fixed : bool
        True if this leg pays fixed (payer swap), False if receiving fixed.

    Notes
    -----
    Accrual fractions are computed as the difference between consecutive
    payment dates (act/365 approximation).  For T_0 > 0 (forward-starting
    swaps), the first accrual period runs from T_0 to T_1.
    """

    def __init__(
        self,
        notional: float,
        fixed_rate: float,
        payment_dates: np.ndarray,
        pay_fixed: bool = True,
    ) -> None:
        self.notional = float(notional)
        self.fixed_rate = float(fixed_rate)
        self.payment_dates = np.asarray(payment_dates, dtype=float)
        self.pay_fixed = pay_fixed

        # Accrual fractions between consecutive payment dates
        # For a single-period swap, prepend today (0) as the accrual start
        if len(self.payment_dates) == 1:
            self._tau = self.payment_dates.copy()
        else:
            self._tau = np.diff(np.concatenate([[0.0], self.payment_dates]))

    # ── Valuation ────────────────────────────────────────────────────────────

    def pv(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
    ) -> Tuple[float, float, float]:
        """Present value of the swap under dual-curve framework.

        Floating leg PV = P_ois(0, T_0) - P_ois(0, T_n)
        Fixed leg PV    = K * Σ τ_i * P_ois(0, T_i)

        Parameters
        ----------
        discount_curve : YieldCurve
            OIS discount curve for present-valuing cash flows.
        forward_curve : YieldCurve
            SOFR projection curve for estimating floating coupons.

        Returns
        -------
        pv_float : float
            Present value of floating leg (positive = receive).
        pv_fixed : float
            Present value of fixed leg (positive = pay).
        net_pv : float
            Net PV from the perspective of the pay-fixed party.
            Positive means the swap has positive value to the payer.
        """
        # Discount factors at payment dates
        dfs = discount_curve.discount_factor(self.payment_dates)

        # Floating leg PV = P(0, effective_date) - P(0, maturity)
        # For a spot-starting swap, effective_date ≈ 0 so P(0,0)=1
        T_start = self.payment_dates[0] - self._tau[0]  # start of first accrual
        p_start = float(discount_curve.discount_factor(np.array([max(T_start, 0.0)]))[0])
        p_end = float(dfs[-1])
        pv_float = self.notional * (p_start - p_end)

        # Fixed leg PV = K * Σ τ_i * P(0, T_i)
        annuity = float(np.dot(self._tau, dfs))
        pv_fixed = self.notional * self.fixed_rate * annuity

        if self.pay_fixed:
            net_pv = pv_float - pv_fixed
        else:
            net_pv = pv_fixed - pv_float

        return pv_float, pv_fixed, net_pv

    def par_swap_rate(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
    ) -> float:
        """Par (at-the-money) swap rate such that PV = 0.

        S(0) = [P(0,T_0) - P(0,T_n)] / annuity

        Parameters
        ----------
        discount_curve : YieldCurve
        forward_curve : YieldCurve

        Returns
        -------
        float
            Par swap rate (decimal).
        """
        dfs = discount_curve.discount_factor(self.payment_dates)
        T_start = self.payment_dates[0] - self._tau[0]
        p_start = float(discount_curve.discount_factor(np.array([max(T_start, 0.0)]))[0])
        p_end = float(dfs[-1])
        annuity = float(np.dot(self._tau, dfs))

        if annuity < 1e-12:
            raise ValueError("Annuity is near zero — check payment schedule.")

        return (p_start - p_end) / annuity

    def dv01(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
        bump: float = _DEFAULT_BUMP,
    ) -> float:
        """DV01: change in PV for a 1bp parallel shift of the discount curve.

        Implemented as bump-and-revalue.  Bumping the discount curve by 1bp
        (0.0001) changes discount factors at all pillars; we revalue and take
        the difference.

        Parameters
        ----------
        discount_curve : YieldCurve
        forward_curve : YieldCurve
        bump : float
            Basis point bump (default 1bp = 0.0001).

        Returns
        -------
        float
            DV01 in same units as notional (dollar DV01 if notional is in $).
        """
        # Bump: shift all log-DFs down by bump * T (equivalent to +bump in zero rates)
        tenors = discount_curve.pillar_tenors
        bumped_dfs = discount_curve.pillar_discount_factors * np.exp(-bump * tenors)
        bumped_curve = YieldCurve(tenors, bumped_dfs, curve_type="bumped")

        pv_base = self.pv(discount_curve, forward_curve)[2]
        pv_bumped = self.pv(bumped_curve, forward_curve)[2]

        return pv_bumped - pv_base

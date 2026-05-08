"""
European Swaption pricing via Black's formula.

A European swaption gives the holder the right (but not the obligation) to
enter a fixed-for-floating swap at expiry.

Payer swaption: right to pay fixed, receive floating.
Receiver swaption: right to receive fixed, pay floating.

Black's formula for swaptions
------------------------------
Price = N * A(0) * [F * N(d1) - K * N(d2)]   (payer)
Price = N * A(0) * [K * N(-d2) - F * N(-d1)] (receiver)

where:
  F   = forward swap rate (par rate of the forward-starting swap)
  K   = strike rate
  A   = annuity = Σ τ_i * P_ois(0, T_i)  (the "natural numeraire")
  d1  = [ln(F/K) + 0.5*σ²*T] / (σ*√T)
  d2  = d1 - σ*√T
  σ   = Black (lognormal) vol OR Normal vol (handled separately)

Normal vol variant (Bachelier model)
-------------------------------------
Price = N * A(0) * (F - K) * N((F-K)/(σ_N*√T)) + σ_N*√T * n((F-K)/(σ_N*√T))

This is the standard formula used for negative-rate environments and is the
market convention for USD swaptions (quoted in "basis-point vol").
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from typing import Dict, Optional, Tuple, Union

from ir_lib.curves.bootstrap import YieldCurve
from ir_lib.models.sabr import VolSurface

_DEFAULT_BUMP = 0.0001  # 1bp for greek calculations
_DEFAULT_VOL_BUMP = 0.0001  # 1bp vol bump for vega


class EuropeanSwaption:
    """European payer or receiver swaption priced via Black/Bachelier formula.

    Parameters
    ----------
    expiry : float
        Option expiry in years.
    swap_tenors : np.ndarray
        Payment dates of the underlying swap in years from today.
        E.g. for a 5Y-expiry, 10Y-tenor swap: np.arange(6, 16).
    strike : float
        Fixed rate of the underlying swap (decimal).
    notional : float
        Notional principal.
    payer : bool
        True = payer swaption (right to pay fixed); False = receiver.
    """

    def __init__(
        self,
        expiry: float,
        swap_tenors: np.ndarray,
        strike: float,
        notional: float = 1.0,
        payer: bool = True,
    ) -> None:
        self.expiry = float(expiry)
        self.swap_tenors = np.asarray(swap_tenors, dtype=float)
        self.strike = float(strike)
        self.notional = float(notional)
        self.payer = payer

        # Accrual fractions for the underlying swap
        self._tau = np.diff(np.concatenate([[expiry], self.swap_tenors]))

    # ── Black's formula (lognormal) ───────────────────────────────────────────

    def black_price(
        self,
        annuity: float,
        forward_swap_rate: float,
        black_vol: float,
    ) -> float:
        """Black's formula for swaption price.

        Parameters
        ----------
        annuity : float
            Present value of a 1-unit coupon stream = Σ τ_i * P(0, T_i).
        forward_swap_rate : float
            Forward par swap rate (decimal).
        black_vol : float
            Black (lognormal) normal vol (decimal).

        Returns
        -------
        float
            Swaption price as fraction of notional.

        Notes
        -----
        Near-ATM (F ≈ K) the formula is numerically stable because d1 → ∞
        at zero vol and the N(d) terms remain bounded.
        """
        F = forward_swap_rate
        K = self.strike
        T = self.expiry

        if T < 1e-8 or black_vol < 1e-8:
            # At expiry, price is intrinsic value
            intrinsic = max(F - K, 0.0) if self.payer else max(K - F, 0.0)
            return self.notional * annuity * intrinsic

        if F <= 0.0 or K <= 0.0:
            raise ValueError("Black formula requires positive F and K.  Use Bachelier for low rates.")

        sigma_sqrt_T = black_vol * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * black_vol**2 * T) / sigma_sqrt_T
        d2 = d1 - sigma_sqrt_T

        if self.payer:
            price = F * norm.cdf(d1) - K * norm.cdf(d2)
        else:
            price = K * norm.cdf(-d2) - F * norm.cdf(-d1)

        return float(self.notional * annuity * price)

    def bachelier_price(
        self,
        annuity: float,
        forward_swap_rate: float,
        normal_vol: float,
    ) -> float:
        """Bachelier (normal model) swaption price using market-standard normal vol.

        Parameters
        ----------
        annuity : float
        forward_swap_rate : float
        normal_vol : float
            Normal (basis-point) vol in decimal (e.g. 0.0090 = 90 bps).

        Returns
        -------
        float
            Swaption price as fraction of notional.
        """
        F = forward_swap_rate
        K = self.strike
        T = self.expiry

        if T < 1e-8 or normal_vol < 1e-8:
            intrinsic = max(F - K, 0.0) if self.payer else max(K - F, 0.0)
            return self.notional * annuity * intrinsic

        sigma_sqrt_T = normal_vol * np.sqrt(T)
        d = (F - K) / sigma_sqrt_T

        if self.payer:
            price = (F - K) * norm.cdf(d) + sigma_sqrt_T * norm.pdf(d)
        else:
            price = (K - F) * norm.cdf(-d) + sigma_sqrt_T * norm.pdf(-d)

        return float(self.notional * annuity * price)

    # ── Full pricing pipeline ─────────────────────────────────────────────────

    def _annuity_and_fwd(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
    ) -> Tuple[float, float]:
        """Compute annuity and forward par swap rate."""
        dfs = discount_curve.discount_factor(self.swap_tenors)
        annuity = float(np.dot(self._tau, dfs))

        p_start = float(discount_curve.discount_factor(np.array([self.expiry]))[0])
        p_end = float(dfs[-1])
        fwd = (p_start - p_end) / annuity if annuity > 1e-10 else 0.0

        return annuity, fwd

    def price(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
        vol_surface: Optional[VolSurface] = None,
        normal_vol: Optional[float] = None,
    ) -> float:
        """Price the swaption using SABR vol or a provided normal vol.

        Parameters
        ----------
        discount_curve : YieldCurve
        forward_curve : YieldCurve
        vol_surface : VolSurface, optional
            Calibrated SABR vol surface.  If provided, looks up the SABR
            params for (expiry, tenor) and evaluates the smile.
        normal_vol : float, optional
            Override vol (decimal).  Used when vol_surface is None.

        Returns
        -------
        float
            Swaption price as fraction of notional.
        """
        annuity, fwd = self._annuity_and_fwd(discount_curve, forward_curve)

        if normal_vol is None:
            if vol_surface is None:
                raise ValueError("Provide either vol_surface or normal_vol.")
            tenor = float(self.swap_tenors[-1] - self.expiry)
            params = vol_surface.get_params(self.expiry, tenor)
            from ir_lib.models.sabr import SABRModel
            sabr = SABRModel(beta=params.beta)
            normal_vol = sabr.hagan_vol(fwd, self.strike, self.expiry,
                                        params.alpha, params.rho, params.nu)

        return self.bachelier_price(annuity, fwd, normal_vol)

    def greeks(
        self,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
        vol_surface: Optional[VolSurface] = None,
        normal_vol: Optional[float] = None,
    ) -> Dict[str, float]:
        """Compute DV01, vega, and gamma via bump-and-revalue.

        Parameters
        ----------
        discount_curve : YieldCurve
        forward_curve : YieldCurve
        vol_surface : VolSurface, optional
        normal_vol : float, optional

        Returns
        -------
        dict
            Keys: 'dv01' ($/bp), 'vega' ($/bp vol), 'gamma' ($/bp²).
        """
        # Resolve vol once for the base case
        annuity, fwd = self._annuity_and_fwd(discount_curve, forward_curve)
        if normal_vol is None:
            if vol_surface is None:
                raise ValueError("Provide either vol_surface or normal_vol.")
            tenor = float(self.swap_tenors[-1] - self.expiry)
            params = vol_surface.get_params(self.expiry, tenor)
            from ir_lib.models.sabr import SABRModel
            sabr = SABRModel(beta=params.beta)
            normal_vol = sabr.hagan_vol(fwd, self.strike, self.expiry,
                                        params.alpha, params.rho, params.nu)

        base_price = self.bachelier_price(annuity, fwd, normal_vol)

        # DV01: parallel shift discount curve by +1bp
        tenors = discount_curve.pillar_tenors
        bumped_dfs = discount_curve.pillar_discount_factors * np.exp(-_DEFAULT_BUMP * tenors)
        bumped_dc = YieldCurve(tenors, bumped_dfs, curve_type="bumped")
        a_up, fwd_up = self._annuity_and_fwd(bumped_dc, forward_curve)
        pv_up = self.bachelier_price(a_up, fwd_up, normal_vol)
        dv01 = (pv_up - base_price) * self.notional

        # Vega: bump normal vol by 1bp
        vol_up = normal_vol + _DEFAULT_VOL_BUMP
        pv_vol_up = self.bachelier_price(annuity, fwd, vol_up)
        vega = (pv_vol_up - base_price) * self.notional

        # Gamma: second derivative of price w.r.t. rate
        tenors_dn = discount_curve.pillar_tenors
        bumped_dfs_dn = discount_curve.pillar_discount_factors * np.exp(+_DEFAULT_BUMP * tenors)
        bumped_dc_dn = YieldCurve(tenors_dn, bumped_dfs_dn, curve_type="bumped_dn")
        a_dn, fwd_dn = self._annuity_and_fwd(bumped_dc_dn, forward_curve)
        pv_dn = self.bachelier_price(a_dn, fwd_dn, normal_vol)

        # Central difference for gamma
        gamma = (pv_up - 2.0 * base_price + pv_dn) / (_DEFAULT_BUMP ** 2) * self.notional

        return {
            "price": base_price * self.notional,
            "dv01": dv01,
            "vega": vega,
            "gamma": gamma,
            "forward_swap_rate": fwd,
            "annuity": annuity,
            "normal_vol": normal_vol,
        }

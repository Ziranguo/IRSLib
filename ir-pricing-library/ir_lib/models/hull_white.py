"""
Hull-White 1-Factor (HW1F) model for term structure dynamics.

The HW1F model (Hull & White, 1990) is the workhorse for Bermudan swaption
pricing on trading desks.  Its affine structure allows analytic bond prices
and makes it possible to calibrate exactly to the initial discount curve.

Model: dr(t) = [θ(t) - a*r(t)]dt + σ dW(t)
  - a: mean reversion speed (controls rate of decay back to long-run level)
  - σ: vol parameter (controls the width of the short-rate distribution)
  - θ(t): time-dependent drift, chosen to fit initial forward curve exactly

Calibration target
------------------
ATM swaption normal vols.  We use the analytic HW swaption vol approximation
(Jamshidian decomposition) to fit (a, σ) efficiently.

Key property: affine structure means P(t,T) = A(t,T) * exp(-B(t,T) * r(t))
where A and B are deterministic functions — this makes MC pricing fast.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from typing import List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.figure

from ir_lib.curves.bootstrap import YieldCurve

# Numerical floor for mean reversion: avoids division-by-zero in B(t,T)
_A_MIN = 1e-6


class HullWhiteModel:
    """Hull-White 1-Factor short-rate model.

    Parameters
    ----------
    a : float
        Mean reversion speed (> 0).  Typical range: 0.01–0.20.
        Higher a → faster decay → less long-tenor vol.
    sigma : float
        Short-rate volatility (> 0).  Typical range: 0.003–0.02.
    discount_curve : YieldCurve
        Market discount curve P_mkt(0, T).  Used to calibrate θ(t) and for
        bond price computation.
    """

    def __init__(
        self,
        a: float,
        sigma: float,
        discount_curve: YieldCurve,
    ) -> None:
        if a <= 0:
            raise ValueError("Mean reversion speed a must be positive.")
        if sigma <= 0:
            raise ValueError("Volatility sigma must be positive.")
        self.a = a
        self.sigma = sigma
        self.discount_curve = discount_curve

    # ── Analytic functions ────────────────────────────────────────────────────

    def B(self, t: Union[float, np.ndarray], T: Union[float, np.ndarray]) -> np.ndarray:
        """B(t,T) = (1 - exp(-a*(T-t))) / a.

        This enters the bond pricing formula P(t,T) = A(t,T) exp(-B(t,T) r(t)).
        In the limit a→0 (random walk), B(t,T) → T-t.

        Parameters
        ----------
        t : float or array-like
        T : float or array-like

        Returns
        -------
        np.ndarray
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        T = np.atleast_1d(np.asarray(T, dtype=float))
        dt = T - t
        # Numerically stable: use Taylor expansion for small a*dt
        a = self.a
        if a < _A_MIN:
            return dt  # limit: B → dt
        return (1.0 - np.exp(-a * dt)) / a

    def A(self, t: Union[float, np.ndarray], T: Union[float, np.ndarray]) -> np.ndarray:
        """A(t,T): the scaling factor in the affine bond price formula.

        Derived by matching the model bond price to the initial market curve:
            A(t,T) = P_mkt(0,T)/P_mkt(0,t) * exp(B(t,T)*f(0,t)
                     - sigma^2/(4a) * B(t,T)^2 * (1 - exp(-2at)))

        Parameters
        ----------
        t : float or array-like
        T : float or array-like

        Returns
        -------
        np.ndarray
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        T = np.atleast_1d(np.asarray(T, dtype=float))

        # Avoid computing log of 0
        t_safe = np.where(t < 1e-10, 1e-10, t)

        P0T = self.discount_curve.discount_factor(T)
        P0t = self.discount_curve.discount_factor(t_safe)

        f0t = self.discount_curve.instantaneous_forward(t_safe)
        B_tT = self.B(t, T)

        a = self.a
        if a < _A_MIN:
            # Random walk limit: sigma^2/(4a) * B^2 * 2a*t → sigma^2/2 * t * B^2
            sigma2_correction = (self.sigma**2 / 2.0) * t_safe * B_tT**2
        else:
            sigma2_correction = (
                self.sigma**2 / (4.0 * a) * B_tT**2 * (1.0 - np.exp(-2.0 * a * t_safe))
            )

        log_A = np.log(P0T / P0t) + B_tT * f0t - sigma2_correction
        return np.exp(log_A)

    def bond_price(
        self,
        t: Union[float, np.ndarray],
        T: Union[float, np.ndarray],
        r_t: Union[float, np.ndarray],
    ) -> np.ndarray:
        """HW model bond price P(t, T) = A(t,T) * exp(-B(t,T) * r(t)).

        Parameters
        ----------
        t : float or array-like
            Pricing time.
        T : float or array-like
            Bond maturity.
        r_t : float or array-like
            Short rate at time t (one value per path).

        Returns
        -------
        np.ndarray
        """
        r_t = np.atleast_1d(np.asarray(r_t, dtype=float))
        A_val = self.A(t, T)
        B_val = self.B(t, T)
        return A_val * np.exp(-B_val * r_t)

    # ── Monte Carlo simulation ─────────────────────────────────────────────────

    def theta(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """θ(t): time-dependent drift ensuring exact fit to initial curve.

        θ(t) = df^M/dt(0,t) + a*f^M(0,t) + sigma^2/(2a)*(1-exp(-2at))

        Computed via finite difference of the instantaneous forward rate.

        Parameters
        ----------
        t : float or array-like

        Returns
        -------
        np.ndarray
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        dt = 1e-5  # step for numerical differentiation of f^M
        t_safe = np.maximum(t, dt)

        f_up = self.discount_curve.instantaneous_forward(t_safe + dt)
        f_dn = self.discount_curve.instantaneous_forward(t_safe - dt)
        df_dt = (f_up - f_dn) / (2.0 * dt)

        f0t = self.discount_curve.instantaneous_forward(t_safe)

        a = self.a
        if a < _A_MIN:
            convexity = self.sigma**2 * t_safe
        else:
            convexity = self.sigma**2 / (2.0 * a) * (1.0 - np.exp(-2.0 * a * t_safe))

        return df_dt + a * f0t + convexity

    def simulate_paths(
        self,
        r0: float,
        T: float,
        n_steps: int,
        n_paths: int,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate short-rate paths via Euler-Maruyama discretisation.

        dR = (θ(t) - a*R) dt + σ dW

        The Euler scheme is sufficient for pricing with large n_steps.
        For production, exact simulation (exact conditional distribution of
        the OU process) would be preferred for efficiency.

        Parameters
        ----------
        r0 : float
            Initial short rate.
        T : float
            Simulation horizon in years.
        n_steps : int
            Number of time steps.
        n_paths : int
            Number of Monte Carlo paths.
        seed : int
            RNG seed for reproducibility.

        Returns
        -------
        paths : np.ndarray, shape (n_steps+1, n_paths)
            Simulated short-rate paths.
        times : np.ndarray, shape (n_steps+1,)
            Time grid.
        """
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        times = np.linspace(0.0, T, n_steps + 1)
        paths = np.zeros((n_steps + 1, n_paths))
        paths[0, :] = r0

        # Pre-compute θ at each time step for efficiency
        theta_vals = self.theta(times[:-1])

        sqrt_dt = np.sqrt(dt)
        for i in range(n_steps):
            dW = rng.standard_normal(n_paths) * sqrt_dt
            r = paths[i, :]
            drift = (theta_vals[i] - self.a * r) * dt
            diffusion = self.sigma * dW
            paths[i + 1, :] = r + drift + diffusion

        return paths, times

    # ── European swaption pricing by MC ───────────────────────────────────────

    def european_swaption_price(
        self,
        swap_tenors: np.ndarray,
        K: float,
        T_expiry: float,
        payer: bool = True,
        n_paths: int = 50000,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """Price a European swaption via Monte Carlo under HW1F.

        At expiry T_expiry, the swaption holder exercises if the value of
        entering the underlying swap is positive.  Under HW1F, swap value
        at any time is an analytic function of the short rate (Jamshidian
        decomposition), so no inner Monte Carlo is needed.

        Parameters
        ----------
        swap_tenors : np.ndarray
            Payment dates of the underlying swap relative to today (in years).
            E.g. for a 5Y×10Y payer: swap_tenors = np.arange(T_expiry+1, T_expiry+11)
        K : float
            Fixed rate of the swap.
        T_expiry : float
            Swaption expiry in years.
        payer : bool
            True for payer (long fixed), False for receiver.
        n_paths : int
            Number of Monte Carlo paths.
        seed : int

        Returns
        -------
        price : float
            Swaption price as fraction of notional.
        std_error : float
            Monte Carlo standard error.
        """
        n_steps = max(int(T_expiry * 100), 50)
        paths, times = self.simulate_paths(
            r0=self.discount_curve.zero_rate(np.array([0.01]))[0],
            T=T_expiry,
            n_steps=n_steps,
            n_paths=n_paths,
            seed=seed,
        )
        r_expiry = paths[-1, :]  # shape (n_paths,)

        # Compute swap value at expiry for each path
        tau = np.diff(np.concatenate([[T_expiry], swap_tenors]))

        # For each path, swap PV = float leg - fixed leg
        # Float leg = P(T_expiry, swap_tenors[0]) - P(T_expiry, swap_tenors[-1])
        #            (holds exactly under any short-rate model)
        # Fixed leg = K * Σ τ_i * P(T_expiry, T_i)
        swap_pvs = np.zeros(n_paths)
        for r in range(0, n_paths, 1000):
            batch = slice(r, min(r + 1000, n_paths))
            r_batch = r_expiry[batch]
            float_leg = (
                self.bond_price(T_expiry, swap_tenors[0], r_batch)
                - self.bond_price(T_expiry, swap_tenors[-1], r_batch)
            )
            fixed_leg = np.zeros(len(r_batch))
            for i, t_i in enumerate(swap_tenors):
                fixed_leg += tau[i] * self.bond_price(T_expiry, t_i, r_batch)
            fixed_leg *= K
            swap_pvs[batch] = float_leg - fixed_leg

        # Swaption payoff
        if payer:
            payoffs = np.maximum(swap_pvs, 0.0)
        else:
            payoffs = np.maximum(-swap_pvs, 0.0)

        # Discount back to time 0 using OIS discount factor
        pv_factor = float(self.discount_curve.discount_factor(np.array([T_expiry]))[0])
        discounted = payoffs * pv_factor

        price = float(np.mean(discounted))
        std_err = float(np.std(discounted) / np.sqrt(n_paths))
        return price, std_err


class HullWhiteCalibrator:
    """Calibrate Hull-White (a, sigma) to ATM swaption normal vols.

    Uses the analytic HW swaption vol approximation for speed:
        σ_HW(T, tenor) ≈ sigma * sqrt((1-exp(-2aT))/(2a)) * B_eff / (S(0) * sqrt(T))

    where B_eff is a tenor-weighted B function accounting for the annuity,
    and S(0) is the par swap rate.

    In practice, this approximation is accurate to within a few bps for
    realistic (a, sigma) values, making it suitable as a calibration
    objective function evaluated thousands of times.
    """

    @staticmethod
    def _hw_swaption_vol_approx(
        a: float,
        sigma: float,
        T_expiry: float,
        swap_tenors: np.ndarray,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
        K: Optional[float] = None,
    ) -> float:
        """Analytic approximation to HW1F swaption normal vol.

        Parameters
        ----------
        a, sigma : float
            HW parameters.
        T_expiry : float
            Swaption expiry.
        swap_tenors : np.ndarray
            Payment dates after expiry.
        discount_curve : YieldCurve
        forward_curve : YieldCurve
        K : float, optional
            Fixed rate.  Uses par swap rate if None.

        Returns
        -------
        float
            Approximate normal vol (decimal).
        """
        # Annuity A = Σ tau_i * P(0, T_i)
        tau = np.diff(np.concatenate([[T_expiry], swap_tenors]))
        P = np.array([discount_curve.discount_factor(np.array([t]))[0] for t in swap_tenors])
        annuity = float(np.dot(tau, P))

        # Par swap rate
        p_start = float(discount_curve.discount_factor(np.array([T_expiry]))[0])
        p_end = float(discount_curve.discount_factor(np.array([swap_tenors[-1]]))[0])
        S0 = (p_start - p_end) / annuity if annuity > 1e-10 else 0.0

        # B-weighted annuity (Jamshidian-style)
        if a < _A_MIN:
            B_eff_sq = np.sum(tau**2 * P**2)
        else:
            B_vals = (1.0 - np.exp(-a * (swap_tenors - T_expiry))) / a
            B_eff_sq = np.sum((tau * P * B_vals)**2) / annuity**2

        # Short-rate variance over [0, T_expiry]
        if a < _A_MIN:
            var = sigma**2 * T_expiry
        else:
            var = sigma**2 / (2.0 * a) * (1.0 - np.exp(-2.0 * a * T_expiry))

        if annuity < 1e-10 or S0 < 1e-10:
            return 0.0

        hw_vol = np.sqrt(var * B_eff_sq) / np.sqrt(T_expiry) if T_expiry > 1e-8 else 0.0
        return float(hw_vol)

    def calibrate_to_atm_vols(
        self,
        atm_vols: np.ndarray,
        expiries: np.ndarray,
        tenors: np.ndarray,
        discount_curve: YieldCurve,
        forward_curve: YieldCurve,
    ) -> Tuple[float, float]:
        """Calibrate (a, sigma) to match ATM vol surface.

        Parameters
        ----------
        atm_vols : np.ndarray
            Shape (n_expiries, n_tenors).  Market normal vols (decimal).
        expiries : np.ndarray
            Expiry years.
        tenors : np.ndarray
            Underlying swap tenor years.
        discount_curve, forward_curve : YieldCurve

        Returns
        -------
        a : float
            Calibrated mean reversion.
        sigma : float
            Calibrated vol.
        """
        A_BOUNDS = (0.001, 2.0)
        SIGMA_BOUNDS = (0.0001, 0.10)

        def objective(params: np.ndarray) -> float:
            a, sigma = float(params[0]), float(params[1])
            if a <= 0 or sigma <= 0:
                return 1e6
            err = 0.0
            for i, T_exp in enumerate(expiries):
                for j, tenor in enumerate(tenors):
                    swap_ends = np.arange(T_exp + 1, T_exp + tenor + 1e-6, 1.0)
                    if len(swap_ends) == 0:
                        continue
                    model_v = self._hw_swaption_vol_approx(
                        a, sigma, T_exp, swap_ends, discount_curve, forward_curve
                    )
                    mkt_v = atm_vols[i, j]
                    err += (model_v - mkt_v) ** 2
            return err

        x0 = np.array([0.05, 0.01])
        result = minimize(
            objective,
            x0,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 5000},
        )
        a, sigma = float(result.x[0]), float(result.x[1])
        a = float(np.clip(a, *A_BOUNDS))
        sigma = float(np.clip(sigma, *SIGMA_BOUNDS))
        return a, sigma

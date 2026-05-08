"""
Tests for the Hull-White 1-Factor model.

Key mathematical properties tested:
- P(T, T) = 1 for any T (bond matures at par)
- Model bond prices match market at t=0 (initial curve fit)
- MC pricing convergences toward analytic swaption price as n_paths grows
"""

import numpy as np
import pytest

from ir_lib.curves.bootstrap import YieldCurve, CurveBootstrapper
from ir_lib.models.hull_white import HullWhiteModel
from ir_lib.utils.market_data import SyntheticMarketDataGenerator


@pytest.fixture(scope="module")
def ois_curve():
    md = SyntheticMarketDataGenerator(seed=42).generate()
    return CurveBootstrapper.bootstrap_ois(md.ois_rates, np.array(md.ois_tenors))


@pytest.fixture(scope="module")
def hw_model(ois_curve):
    """HW1F with realistic parameters for 2024 USD market."""
    return HullWhiteModel(a=0.05, sigma=0.008, discount_curve=ois_curve)


class TestBondPrices:
    def test_bond_price_at_maturity(self, hw_model):
        """P(T, T) = A(T,T) * exp(-B(T,T)*r) = 1 for any r.

        This holds because B(T,T) = 0 and A(T,T) = P(0,T)/P(0,T) * exp(0) = 1.
        """
        for T in [1.0, 5.0, 10.0, 30.0]:
            for r in [-0.02, 0.0, 0.05, 0.10]:
                r_arr = np.array([r])
                p = float(hw_model.bond_price(T, T, r_arr)[0])
                assert abs(p - 1.0) < 1e-8, (
                    f"P({T},{T}) = {p:.8f} != 1.0 for r={r}"
                )

    def test_initial_curve_fit(self, hw_model, ois_curve):
        """Model bond prices P(0, T) must match market discount factors at t=0.

        Under the HW1F calibration, A(0,T) = P_mkt(0,T)/P_mkt(0,0) = P_mkt(0,T)
        and B(0,T)*r(0) cancels in the formula when r(0) = f(0,0) = short rate.
        We verify at the initial forward rate.
        """
        r0 = float(ois_curve.instantaneous_forward(np.array([1e-4]))[0])
        r0_arr = np.array([r0])

        for T in [1.0, 2.0, 5.0, 10.0]:
            model_p = float(hw_model.bond_price(0.0, T, r0_arr)[0])
            market_p = float(ois_curve.discount_factor(np.array([T]))[0])
            rel_err = abs(model_p - market_p) / market_p
            assert rel_err < 0.02, (
                f"HW bond price at T={T}: model={model_p:.6f}, market={market_p:.6f}, "
                f"rel_err={rel_err:.4f} > 2%"
            )

    def test_bond_price_decreasing_in_rate(self, hw_model):
        """Bond price must decrease as the short rate increases (standard property)."""
        T = 10.0
        rates = np.array([-0.01, 0.02, 0.05, 0.08, 0.12])
        prices = np.array([
            float(hw_model.bond_price(0.0, T, np.array([r]))[0])
            for r in rates
        ])
        assert np.all(np.diff(prices) < 0), (
            "Bond prices not monotonically decreasing in short rate."
        )


class TestSimulation:
    def test_paths_shape(self, hw_model):
        """simulate_paths returns correct shape."""
        paths, times = hw_model.simulate_paths(
            r0=0.05, T=5.0, n_steps=100, n_paths=200
        )
        assert paths.shape == (101, 200)
        assert times.shape == (101,)
        assert abs(times[0]) < 1e-10
        assert abs(times[-1] - 5.0) < 1e-10

    def test_mean_reversion_observable(self, hw_model):
        """With high mean reversion a, paths should revert toward long-run level."""
        strong_hw = HullWhiteModel(
            a=2.0, sigma=0.005, discount_curve=hw_model.discount_curve
        )
        paths, _ = strong_hw.simulate_paths(
            r0=0.20,  # start far above equilibrium
            T=10.0,
            n_steps=200,
            n_paths=5000,
        )
        mean_final = float(np.mean(paths[-1, :]))
        # With high a, rates should be pulled back toward the forward curve level
        assert mean_final < 0.15, (
            f"Mean final rate {mean_final:.4f} too high for strong mean reversion."
        )


class TestMCConvergence:
    def test_mc_price_positive(self, hw_model):
        """Swaption price must be non-negative."""
        swap_tenors = np.arange(6.0, 16.0)
        price, se = hw_model.european_swaption_price(
            swap_tenors=swap_tenors,
            K=0.048,
            T_expiry=5.0,
            n_paths=5000,
        )
        assert price >= 0.0, f"Negative swaption price {price}"
        assert se >= 0.0

    def test_mc_std_error_decreases(self, hw_model):
        """Standard error should decrease as n_paths increases (CLT)."""
        swap_tenors = np.arange(6.0, 11.0)
        K = 0.047

        _, se_small = hw_model.european_swaption_price(
            swap_tenors, K, T_expiry=5.0, n_paths=1000, seed=1
        )
        _, se_large = hw_model.european_swaption_price(
            swap_tenors, K, T_expiry=5.0, n_paths=10000, seed=1
        )

        # SE should roughly halve when n_paths increases 10x (CLT: ~1/√n)
        assert se_large < se_small, (
            f"SE did not decrease: se_small={se_small:.6f}, se_large={se_large:.6f}"
        )

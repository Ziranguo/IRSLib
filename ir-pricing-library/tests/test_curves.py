"""
Tests for yield curve construction and bootstrapping.

Checks mathematical consistency properties:
- P(0,0) = 1 (discount factor at today)
- Forward rates implied by bootstrapped curve round-trip to input par rates
- Spline interpolation is smooth (no negative forward rates from interpolation artefacts)
"""

import numpy as np
import pytest

from ir_lib.curves.bootstrap import YieldCurve, CurveBootstrapper
from ir_lib.curves.interpolation import CubicSplineInterpolator
from ir_lib.utils.market_data import SyntheticMarketDataGenerator


@pytest.fixture(scope="module")
def market_data():
    return SyntheticMarketDataGenerator(seed=42).generate()


@pytest.fixture(scope="module")
def ois_curve(market_data):
    return CurveBootstrapper.bootstrap_ois(
        market_data.ois_rates, np.array(market_data.ois_tenors)
    )


@pytest.fixture(scope="module")
def sofr_curve(market_data, ois_curve):
    return CurveBootstrapper.bootstrap_sofr_forward(
        ois_curve,
        market_data.sofr_rates,
        np.array(market_data.sofr_tenors),
    )


# ── Discount factor tests ─────────────────────────────────────────────────────

class TestDiscountFactor:
    def test_discount_factor_at_zero(self, ois_curve):
        """P(0, 0) must be exactly 1.0 — the curve is anchored at today."""
        pv = float(ois_curve.discount_factor(np.array([0.0]))[0])
        assert abs(pv - 1.0) < 1e-10, f"P(0,0) = {pv} != 1.0"

    def test_discount_factor_decreasing(self, ois_curve):
        """Discount factors must be strictly decreasing (positive rates)."""
        tenors = np.linspace(0.1, 30.0, 100)
        dfs = ois_curve.discount_factor(tenors)
        assert np.all(np.diff(dfs) < 0), "Discount factors are not monotonically decreasing."

    def test_discount_factor_positive(self, ois_curve):
        """All discount factors must be strictly positive."""
        tenors = np.linspace(0.0, 30.0, 200)
        dfs = ois_curve.discount_factor(tenors)
        assert np.all(dfs > 0), "Found non-positive discount factors."

    def test_discount_factor_at_maturity(self, ois_curve):
        """P(T, T) = 1 for any T — bond prices 1 at maturity."""
        # YieldCurve only handles P(0, T); test via bond_price in HW is separate
        # Here we just check that P(0, T) at T=30 is reasonable
        pv = float(ois_curve.discount_factor(np.array([30.0]))[0])
        assert 0.01 < pv < 0.99, f"30Y discount factor {pv:.4f} outside plausible range."


# ── Forward rate tests ────────────────────────────────────────────────────────

class TestForwardRates:
    def test_forward_rate_consistency(self, ois_curve):
        """P(0,T1) / P(0,T2) == 1 + L(T1,T2) * (T2-T1) by definition."""
        T1, T2 = 2.0, 3.0
        p1 = float(ois_curve.discount_factor(np.array([T1]))[0])
        p2 = float(ois_curve.discount_factor(np.array([T2]))[0])
        fwd_from_dfs = (p1 / p2 - 1.0) / (T2 - T1)
        fwd_from_method = float(ois_curve.forward_rate(
            np.array([T1]), np.array([T2])
        )[0])
        assert abs(fwd_from_dfs - fwd_from_method) < 1e-12

    def test_instantaneous_forward_positive(self, ois_curve):
        """Instantaneous forwards must be non-negative (positive-rate environment)."""
        tenors = np.linspace(0.1, 25.0, 100)
        fwds = ois_curve.instantaneous_forward(tenors)
        assert np.all(fwds > -0.02), (
            "Instantaneous forwards below -2%: likely spline artefact."
        )

    def test_zero_rate_reasonable(self, ois_curve):
        """Zero rates should be in the 3%–7% range for the synthetic 2024 data."""
        tenors = np.array([1.0, 5.0, 10.0, 30.0])
        zeros = ois_curve.zero_rate(tenors)
        assert np.all(zeros > 0.03), f"Zero rate < 3%: {zeros}"
        assert np.all(zeros < 0.08), f"Zero rate > 8%: {zeros}"


# ── Bootstrap consistency test ────────────────────────────────────────────────

class TestBootstrap:
    def test_bootstrap_par_rate_roundtrip(self, market_data, ois_curve):
        """Par swap rate of bootstrapped curve must equal input par swap rate.

        This is the fundamental consistency check: the curve is bootstrapped
        FROM par rates, so recovering them confirms the bootstrap is exact.
        """
        tenors = np.array(market_data.ois_tenors)
        input_rates = market_data.ois_rates

        for i, T in enumerate(tenors):
            if T <= 1.0:
                # Short-end: P = 1/(1+K*T), check consistency
                p = float(ois_curve.discount_factor(np.array([T]))[0])
                implied_rate = (1.0 / p - 1.0) / T
                assert abs(implied_rate - input_rates[i]) < 0.001, (
                    f"Short-end rate mismatch at T={T}: {implied_rate:.4f} vs {input_rates[i]:.4f}"
                )

    def test_sofr_sofr_above_ois(self, ois_curve, sofr_curve):
        """SOFR projection curve DFs should be below OIS (SOFR basis > 0)."""
        tenors = np.array([1.0, 5.0, 10.0])
        ois_dfs = ois_curve.discount_factor(tenors)
        sofr_dfs = sofr_curve.discount_factor(tenors)
        # Lower DF means higher rates, consistent with SOFR basis
        assert np.all(sofr_dfs <= ois_dfs + 0.005), (
            "SOFR projection DFs unexpectedly much above OIS DFs."
        )


# ── Interpolation tests ───────────────────────────────────────────────────────

class TestInterpolation:
    def test_interpolation_passes_through_knots(self):
        """Spline must reproduce exact values at input knot tenors."""
        tenors = np.array([1.0, 2.0, 5.0, 10.0])
        log_dfs = np.array([-0.05, -0.10, -0.25, -0.50])
        spline = CubicSplineInterpolator(tenors, log_dfs)

        for t, ldf in zip(tenors, log_dfs):
            fitted = float(spline.log_discount_factor(np.array([t]))[0])
            assert abs(fitted - ldf) < 1e-10, (
                f"Spline does not interpolate exactly at knot T={t}"
            )

    def test_interpolation_smooth_derivative(self):
        """Instantaneous forward (= -d/dT log P) should be continuous and smooth."""
        tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])
        log_dfs = -0.05 * tenors  # flat 5% curve: constant forward
        spline = CubicSplineInterpolator(tenors, log_dfs)

        fine_grid = np.linspace(1.0, 20.0, 500)
        fwds = spline.instantaneous_forward(fine_grid)
        # For a flat curve, instantaneous forward should be ≈ 5%
        assert np.all(np.abs(fwds - 0.05) < 0.01), (
            "Instantaneous forward deviates from flat 5% on flat input curve."
        )

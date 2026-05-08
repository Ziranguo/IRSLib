"""
Tests for European and Bermudan swaption pricing.

Key no-arbitrage conditions:
- Payer - Receiver = Forward Swap Value (put-call parity)
- Bermudan >= corresponding European (early exercise has non-negative value)
- Swaption price >= intrinsic value (no early exercise for European — but check positivity)
"""

import numpy as np
import pytest

from ir_lib.curves.bootstrap import YieldCurve, CurveBootstrapper
from ir_lib.models.hull_white import HullWhiteModel
from ir_lib.products.swap import InterestRateSwap
from ir_lib.products.swaption import EuropeanSwaption
from ir_lib.products.bermudan_swaption import BermudanSwaption
from ir_lib.utils.market_data import SyntheticMarketDataGenerator


@pytest.fixture(scope="module")
def ois_curve():
    md = SyntheticMarketDataGenerator(seed=42).generate()
    return CurveBootstrapper.bootstrap_ois(md.ois_rates, np.array(md.ois_tenors))


@pytest.fixture(scope="module")
def sofr_curve(ois_curve):
    md = SyntheticMarketDataGenerator(seed=42).generate()
    return CurveBootstrapper.bootstrap_sofr_forward(
        ois_curve, md.sofr_rates, np.array(md.sofr_tenors)
    )


@pytest.fixture(scope="module")
def hw_model(ois_curve):
    return HullWhiteModel(a=0.05, sigma=0.008, discount_curve=ois_curve)


# ── European swaption tests ───────────────────────────────────────────────────

class TestPutCallParity:
    def test_payer_minus_receiver_equals_forward_swap(self, ois_curve, sofr_curve):
        """Payer - Receiver = PV(forward swap at strike K).

        This is the model-independent put-call parity for swaptions.
        It holds for ANY vol (Bachelier or Black), so we can test it cleanly.
        """
        expiry = 5.0
        swap_tenors = np.arange(6.0, 11.0)  # 5Y swap starting at expiry
        K = 0.048  # choose a fixed strike (not necessarily ATM)
        notional = 1_000_000.0
        normal_vol = 0.0090  # 90bps — arbitrary, same for both

        payer = EuropeanSwaption(expiry, swap_tenors, K, notional, payer=True)
        receiver = EuropeanSwaption(expiry, swap_tenors, K, notional, payer=False)

        payer_price = payer.price(ois_curve, sofr_curve, normal_vol=normal_vol)
        receiver_price = receiver.price(ois_curve, sofr_curve, normal_vol=normal_vol)

        # Forward swap: pay fixed K, receive floating
        # PV = float_leg - fixed_leg = (P(0,T_start) - P(0,T_end)) - K * annuity
        dfs = ois_curve.discount_factor(swap_tenors)
        tau = np.diff(np.concatenate([[expiry], swap_tenors]))
        annuity = float(np.dot(tau, dfs))
        p_start = float(ois_curve.discount_factor(np.array([expiry]))[0])
        p_end = float(dfs[-1])
        fwd_swap_pv = (p_start - p_end - K * annuity) * notional

        parity_diff = (payer_price - receiver_price) - fwd_swap_pv
        assert abs(parity_diff) < 1.0, (  # within $1 on $1M notional = 0.1bp
            f"Put-call parity violated: diff = ${parity_diff:.2f} on ${notional:,.0f} notional."
        )


class TestSwaptionSanity:
    def test_swaption_price_positive(self, ois_curve, sofr_curve):
        """Option price must be non-negative."""
        expiry = 5.0
        swap_tenors = np.arange(6.0, 16.0)
        for payer in [True, False]:
            s = EuropeanSwaption(expiry, swap_tenors, 0.05, 1.0, payer=payer)
            p = s.price(ois_curve, sofr_curve, normal_vol=0.0090)
            assert p >= 0.0, f"Negative swaption price: {p}"

    def test_swaption_price_increases_with_vol(self, ois_curve, sofr_curve):
        """Higher vol → higher swaption price (standard monotonicity)."""
        expiry = 3.0
        swap_tenors = np.arange(4.0, 9.0)
        K = 0.047
        s = EuropeanSwaption(expiry, swap_tenors, K, 1.0, payer=True)

        p_low = s.price(ois_curve, sofr_curve, normal_vol=0.0060)
        p_high = s.price(ois_curve, sofr_curve, normal_vol=0.0120)
        assert p_high > p_low, (
            f"Price at higher vol ({p_high:.6f}) <= price at lower vol ({p_low:.6f})."
        )

    def test_greeks_keys_present(self, ois_curve, sofr_curve):
        """greeks() must return a dict with dv01, vega, gamma."""
        s = EuropeanSwaption(5.0, np.arange(6.0, 11.0), 0.048, 1.0)
        g = s.greeks(ois_curve, sofr_curve, normal_vol=0.0090)
        for key in ["dv01", "vega", "gamma", "price"]:
            assert key in g, f"Missing key '{key}' in greeks dict."


# ── Bermudan swaption tests ───────────────────────────────────────────────────

class TestBermudanGEEuropean:
    def test_bermudan_ge_european(self, hw_model, ois_curve, sofr_curve):
        """Bermudan price >= corresponding European price.

        The Bermudan grants additional early exercise rights.  Adding
        constraints cannot increase value, so Bermudan >= European always.
        This is tested at the last exercise date (which coincides with the
        European expiry).
        """
        expiry = 5.0
        swap_tenors = np.arange(6.0, 11.0)  # 5Y swap starting at expiry
        K = 0.048
        notional = 1.0

        # European: exercise only at T=5Y
        euro = EuropeanSwaption(expiry, swap_tenors, K, notional, payer=True)
        euro_price, euro_se = hw_model.european_swaption_price(
            swap_tenors=swap_tenors,
            K=K,
            T_expiry=expiry,
            n_paths=10000,
        )

        # Bermudan: exercise at T=1,2,3,4,5 (annual)
        exercise_dates = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        berm = BermudanSwaption(exercise_dates, swap_tenors, K, notional, payer=True)
        berm_price, berm_se, _ = berm.price_lsm(hw_model, n_paths=10000, seed=99)

        # Allow for MC noise: use 3-sigma tolerance
        tolerance = 3.0 * (euro_se + berm_se) + 0.0001
        assert berm_price >= euro_price - tolerance, (
            f"Bermudan ({berm_price:.6f}) < European ({euro_price:.6f}), "
            f"difference exceeds {tolerance:.6f} (3-sigma)."
        )

    def test_bermudan_price_positive(self, hw_model):
        """Bermudan price must be non-negative."""
        exercise_dates = np.array([2.0, 3.0, 4.0, 5.0])
        swap_tenors = np.arange(6.0, 11.0)
        berm = BermudanSwaption(exercise_dates, swap_tenors, 0.05, 1.0, payer=True)
        price, se, _ = berm.price_lsm(hw_model, n_paths=5000, seed=42)
        assert price >= 0.0, f"Negative Bermudan price: {price}"

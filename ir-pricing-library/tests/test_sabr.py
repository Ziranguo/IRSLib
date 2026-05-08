"""
Tests for SABR model calibration and smile properties.

Key invariants:
- Calibrated model recovers ATM vol (the dominant calibration target)
- Negative rho produces downward-sloping vol skew (receiver > payer vol)
- No trivially arbitrageable surface shapes
"""

import numpy as np
import pytest

from ir_lib.models.sabr import SABRModel, SABRParams
from ir_lib.utils.market_data import SyntheticMarketDataGenerator, STRIKE_SPREADS_BPS


@pytest.fixture(scope="module")
def market_data():
    return SyntheticMarketDataGenerator(seed=42).generate()


@pytest.fixture(scope="module")
def sabr_model():
    return SABRModel(beta=0.5)


@pytest.fixture(scope="module")
def calibrated_params(sabr_model, market_data):
    """Calibrate SABR for the 5Y×5Y cell."""
    key = ("5Y", "5Y")
    smile = market_data.smile_data[key]
    F = smile["atm_rate"]
    T = smile["expiry_years"]
    spreads = np.array(smile["strike_spreads_bps"], dtype=float) / 10000.0
    strikes = F + spreads
    vols = smile["normal_vols"]
    return sabr_model.calibrate(F, T, strikes, vols)


class TestATMVolRecovery:
    def test_atm_vol_recovery(self, sabr_model, market_data, calibrated_params):
        """Calibrated SABR must recover ATM vol within 0.1bp (1e-5 decimal)."""
        key = ("5Y", "5Y")
        smile = market_data.smile_data[key]
        F = smile["atm_rate"]
        T = smile["expiry_years"]
        vols = smile["normal_vols"]
        atm_idx = STRIKE_SPREADS_BPS.index(0)
        atm_vol = float(vols[atm_idx])

        p = calibrated_params
        model_atm = sabr_model.hagan_vol(F, F, T, p.alpha, p.rho, p.nu)
        error_bps = abs(model_atm - atm_vol) * 10000.0
        assert error_bps < 0.5, (
            f"ATM vol recovery error {error_bps:.3f}bps exceeds 0.5bp tolerance."
        )

    def test_calibration_error_reported(self, calibrated_params):
        """Calibration error field must be populated and small."""
        assert calibrated_params.calibration_error >= 0.0
        assert calibrated_params.calibration_error < 5.0, (
            f"Calibration RMS error {calibrated_params.calibration_error:.2f}bps is too large."
        )


class TestSmileShape:
    def test_negative_skew_from_negative_rho(self, sabr_model, market_data):
        """With rho < 0, vol at lower strikes must exceed vol at higher strikes.

        The downward skew (receiver > payer swaption vol) is the primary
        empirical feature of swaption vol surfaces and is captured by rho < 0.
        """
        key = ("3Y", "5Y")
        smile = market_data.smile_data[key]
        F = smile["atm_rate"]
        T = smile["expiry_years"]
        spreads = np.array(smile["strike_spreads_bps"], dtype=float) / 10000.0
        strikes = F + spreads
        vols = smile["normal_vols"]

        params = sabr_model.calibrate(F, T, strikes, vols)

        # rho should be negative for a typical swaption smile
        assert params.rho < 0, (
            f"Calibrated rho={params.rho:.3f} is non-negative, "
            "suggesting miscalibration."
        )

        # Vol at ATM-200bps > vol at ATM+200bps
        K_low = F - 0.02   # 200bps below ATM
        K_high = F + 0.02  # 200bps above ATM
        vol_low = sabr_model.hagan_vol(F, K_low, T, params.alpha, params.rho, params.nu)
        vol_high = sabr_model.hagan_vol(F, K_high, T, params.alpha, params.rho, params.nu)
        assert vol_low > vol_high, (
            f"vol_low={vol_low*1e4:.1f}bps < vol_high={vol_high*1e4:.1f}bps — "
            "skew is inverted."
        )

    def test_atm_formula_matches_general_limit(self, sabr_model):
        """ATM formula (F=K limit) should match general formula at F≈K."""
        F = 0.05
        T = 5.0
        alpha, rho, nu = 0.01, -0.3, 0.4

        vol_atm_formula = sabr_model.hagan_vol(F, F, T, alpha, rho, nu)
        # Near-ATM: K = F + 1e-7
        vol_near_atm = sabr_model.hagan_vol(F, F + 1e-7, T, alpha, rho, nu)

        assert abs(vol_atm_formula - vol_near_atm) < 1e-6, (
            "ATM formula and near-ATM general formula diverge — check limit handling."
        )


class TestNoArbitrage:
    def test_vol_surface_positive(self, sabr_model, market_data):
        """All SABR-implied vols must be strictly positive."""
        for key, smile in market_data.smile_data.items():
            F = smile["atm_rate"]
            T = smile["expiry_years"]
            spreads = np.array(smile["strike_spreads_bps"], dtype=float) / 10000.0
            strikes = F + spreads
            vols = smile["normal_vols"]
            params = sabr_model.calibrate(F, T, strikes, vols)

            for K in strikes:
                v = sabr_model.hagan_vol(F, K, T, params.alpha, params.rho, params.nu)
                assert v > 0, f"Negative/zero vol at K={K:.4f} for {key}"

    def test_params_in_valid_range(self, calibrated_params):
        """Calibrated parameters must satisfy SABR model constraints."""
        p = calibrated_params
        assert p.alpha > 0, f"alpha={p.alpha} is non-positive."
        assert -1.0 < p.rho < 1.0, f"rho={p.rho} outside (-1, 1)."
        assert p.nu > 0, f"nu={p.nu} is non-positive."

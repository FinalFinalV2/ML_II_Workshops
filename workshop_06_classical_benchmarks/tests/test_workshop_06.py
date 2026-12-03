"""
Autograding test suite for Workshop 06: Classical Models as Benchmarks (ETS, ARIMA, SARIMA & ARIMAX).
Total: 100 Points across 7 Test Cases.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nb_loader import load_submission

module = load_submission()

load_classical_data = getattr(module, "load_classical_data", None)
diagnose_stationarity = getattr(module, "diagnose_stationarity", None)
apply_differencing = getattr(module, "apply_differencing", None)
fit_ets_forecast = getattr(module, "fit_ets_forecast", None)
fit_sarimax_forecast = getattr(module, "fit_sarimax_forecast", None)
select_arima_order_grid = getattr(module, "select_arima_order_grid", None)
audit_model_summary = getattr(module, "audit_model_summary", None)
fit_dynamic_regression_arimax = getattr(module, "fit_dynamic_regression_arimax", None)
walk_forward_classical_benchmark = getattr(module, "walk_forward_classical_benchmark", None)


def test_01_load_classical_data():
    """Test 1: Macroeconomic data ingestion and monthly frequency verification (10 pts)."""
    assert callable(load_classical_data), "load_classical_data() not implemented"
    data = load_classical_data(start_date="2000-01-01")
    assert isinstance(data, dict), "load_classical_data() must return a dict"

    for key in ("indpro", "rsafs", "cpi", "oil"):
        assert key in data, f"Missing key '{key}'"
        s = data[key]
        assert isinstance(s, pd.Series), f"data['{key}'] must be a pd.Series"
        assert isinstance(s.index, pd.DatetimeIndex), f"data['{key}'] must have DatetimeIndex"
        assert s.index.is_monotonic_increasing, f"data['{key}'] index must be sorted"
        assert s.index[0] >= pd.Timestamp("2000-01-01"), f"data['{key}'] must start >= 2000-01-01"
        assert len(s) >= 250, f"data['{key}'] expected >= 250 monthly observations"
        assert s.isna().sum() == 0, f"data['{key}'] must not contain NaNs"


def test_02_stationarity_and_differencing():
    """Test 2: Complementary ADF + KPSS diagnostics and differencing (15 pts)."""
    assert callable(diagnose_stationarity), "diagnose_stationarity() not implemented"
    assert callable(apply_differencing), "apply_differencing() not implemented"

    rng = np.random.default_rng(42)
    dates = pd.date_range("2000-01-01", periods=240, freq="MS")
    wn = pd.Series(rng.normal(0.0, 1.0, 240), index=dates)
    rw = pd.Series(np.cumsum(rng.normal(0.1, 1.0, 240)), index=dates)

    diag_wn = diagnose_stationarity(wn, regression="c")
    assert diag_wn["is_stationary_adf"] is True, "White noise should reject ADF unit root"
    assert diag_wn["is_stationary_kpss"] is True, "White noise should not reject KPSS stationarity"
    assert diag_wn["recommended_d"] == 0, "White noise should recommend d=0"

    diag_rw = diagnose_stationarity(rw, regression="c")
    assert diag_rw["recommended_d"] == 1, "Drifting random walk should recommend d=1"

    diff_rw = apply_differencing(rw, d=1, D=0)
    assert len(diff_rw) == 239, "First difference of 240 obs must have 239 rows"
    assert diff_rw.isna().sum() == 0

    diff_seas = apply_differencing(rw, d=1, D=1, m=12)
    assert len(diff_seas) == 227, "Seasonal (m=12) + ordinary difference must drop 13 rows"

    with pytest.raises(ValueError):
        apply_differencing(rw, d=-1)


def test_03_ets_damped_and_seasonal():
    """Test 3: State-space ETSModel fitting for damped trend and seasonal series (15 pts)."""
    assert callable(fit_ets_forecast), "fit_ets_forecast() not implemented"
    data = load_classical_data(start_date="2005-01-01")

    fitted_ip, fc_ip = fit_ets_forecast(
        data["indpro"].iloc[:180], steps=6, error="add", trend="add", damped_trend=True
    )
    assert len(fc_ip) == 6, "ETS forecast length must equal steps=6"
    assert np.isfinite(fc_ip.values).all(), "ETS forecasts must be finite"
    assert hasattr(fitted_ip, "aic"), "Fitted ETS result must expose AIC"

    fitted_rs, fc_rs = fit_ets_forecast(
        data["rsafs"].iloc[:180], steps=12, error="add", trend="add", damped_trend=True,
        seasonal="mul", seasonal_periods=12
    )
    assert len(fc_rs) == 12, "Seasonal ETS forecast length must equal steps=12"
    assert np.isfinite(fc_rs.values).all()
    # Seasonal retail forecasts should exhibit meaningful seasonal spread
    assert (fc_rs.max() - fc_rs.min()) > 1000.0, "Seasonal ETS should capture retail seasonality"


def test_04_sarimax_grid_and_summary_audit():
    """Test 4: SARIMAX fitting, BIC order grid search, and summary forensics (20 pts)."""
    assert callable(fit_sarimax_forecast), "fit_sarimax_forecast() not implemented"
    assert callable(select_arima_order_grid), "select_arima_order_grid() not implemented"
    assert callable(audit_model_summary), "audit_model_summary() not implemented"

    data = load_classical_data(start_date="2005-01-01")
    train = data["indpro"].iloc[:180]

    grid = select_arima_order_grid(train, p_range=(0, 1), d=1, q_range=(0, 1), criterion="bic")
    assert "best_order" in grid and "best_score" in grid and "results_table" in grid
    assert isinstance(grid["best_order"], tuple) and len(grid["best_order"]) == 3
    assert isinstance(grid["results_table"], pd.DataFrame) and len(grid["results_table"]) == 4

    fitted, fc = fit_sarimax_forecast(train, steps=6, order=grid["best_order"])
    assert len(fc) == 6 and np.isfinite(fc.values).all()

    audit = audit_model_summary(fitted, nlags=12)
    for k in ("aic", "bic", "sigma2", "ljung_box_stat", "ljung_box_p", "is_white_noise", "converged"):
        assert k in audit, f"Missing audit key '{k}'"
    assert 0.0 <= audit["ljung_box_p"] <= 1.0
    assert audit["sigma2"] > 0.0


def test_05_dynamic_regression_arimax():
    """Test 5: Dynamic regression with ARIMA errors on CPI growth and lagged oil (15 pts)."""
    assert callable(fit_dynamic_regression_arimax), "fit_dynamic_regression_arimax() not implemented"

    data = load_classical_data(start_date="2000-01-01")
    cpi_g = data["cpi"].pct_change() * 100.0
    oil_g = data["oil"].pct_change() * 100.0
    df = pd.DataFrame({"cpi_g": cpi_g, "oil_lag1": oil_g.shift(1)}).dropna()

    y_tr = df["cpi_g"].iloc[:200]
    x_tr = df[["oil_lag1"]].iloc[:200]
    x_fu = df[["oil_lag1"]].iloc[200:206]

    fitted, fc = fit_dynamic_regression_arimax(y_tr, x_tr, x_fu, order=(1, 0, 1))
    assert len(fc) == 6 and np.isfinite(fc.values).all()

    # Misaligned indices must raise AssertionError
    with pytest.raises(AssertionError):
        fit_dynamic_regression_arimax(y_tr, x_tr.iloc[1:], x_fu, order=(1, 0, 1))


def test_06_walk_forward_classical_benchmark():
    """Test 6: Identical walk-forward showdown comparing Naive, ETS, and ARIMA (15 pts)."""
    assert callable(walk_forward_classical_benchmark), "walk_forward_classical_benchmark() not implemented"

    data = load_classical_data(start_date="2005-01-01")
    scores = walk_forward_classical_benchmark(
        data["indpro"].iloc[:210],
        ets_kwargs={"error": "add", "trend": "add", "damped_trend": True, "seasonal": None},
        arima_order=(1, 1, 1),
        seasonal_order=(0, 0, 0, 0),
        n_splits=4,
        train_window=160,
        horizon=3,
    )
    assert isinstance(scores, dict)
    for model_name in ("naive", "ets", "arima"):
        assert model_name in scores, f"Missing model '{model_name}'"
        for metric in ("rmse", "mae", "mase"):
            assert metric in scores[model_name], f"Missing metric '{metric}' for {model_name}"
            assert scores[model_name][metric] > 0.0
            assert np.isfinite(scores[model_name][metric])


def test_07_answers_to_practical_questions():
    """Test 7: Verification of written answers to the 3 syllabus practical questions (10 pts)."""
    target = os.environ.get("AUTOGRADE_TARGET", "auto").lower()
    base = Path(__file__).resolve().parent.parent
    if target in ("instructor", "solution"):
        nb_path = base / "instructor" / "workshop_06_solution.ipynb"
    else:
        nb_path = base / "student" / "workshop_06.ipynb"

    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Extract only the Task 7 markdown cell(s) so prompt text in earlier tasks does not falsely pass
    clinic_text = ""
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            txt = "".join(cell.get("source", []))
            if "Task 7" in txt or "Question 1" in txt:
                clinic_text += txt.lower() + "\n"

    # Strip placeholder italics so unfilled student stubs fail cleanly
    assert "[write your response here" not in clinic_text, "Replace placeholder prompts with your written answers."
    assert ("walk-forward" in clinic_text or "identical" in clinic_text) and "ets" in clinic_text and "arima" in clinic_text, \
        "Missing explanation for Q1: comparing ARIMA and ETS on identical walk-forward splits."
    assert ("bic" in clinic_text or "aic" in clinic_text) and ("hide" in clinic_text or "overfit" in clinic_text or "root" in clinic_text or "residual" in clinic_text), \
        "Missing explanation for Q2: choosing ARIMA order and what automatic selection can hide."
    assert ("ljung" in clinic_text or "residual" in clinic_text) and ("p-value" in clinic_text or "summary" in clinic_text or "aic" in clinic_text), \
        "Missing explanation for Q3: which parts of an ARIMA summary table matter for forecasting."

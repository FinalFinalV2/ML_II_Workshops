#!/usr/bin/env python3
"""
Step-by-step progressive hints for Workshop 06: Classical Models as Benchmarks (ETS, ARIMA, SARIMA & ARIMAX).

Provides exactly three progressive hints per problem (Intuition, Formula/API, and
Implementation/Pitfalls) for all nine coding problems and three syllabus clinic questions.

Usage (Terminal):
    ``python hints.py --list``
    ``python hints.py --task <name> [--level 1|2|3]``
    ``python hints.py --all``

Usage (Jupyter Notebook):
    ``from hints import hint, list_hints``
    ``list_hints()``
    ``hint("walk_forward_classical_benchmark")``
    ``hint("walk_forward_classical_benchmark", level=1)``
"""

import argparse
from typing import Any, Dict, List, Optional, Tuple

BLUE = "\033[94m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


HINTS: Dict[str, Dict[str, Any]] = {
    "load_classical_data": {
        "title": "Task 1: Macroeconomic Data Ingestion (load_classical_data)",
        "signature": "def load_classical_data(start_date: str = '2000-01-01') -> Dict[str, pd.Series]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Ingest INDPRO, RSAFS, CPIAUCSL, and MCOILWTICO into clean monthly Series sliced from start_date onward.",
                None,
            ),
            (
                "Hint 2 — Parsing & Frequency",
                "Parse dates with pd.to_datetime, sort chronologically, drop duplicate timestamps, coerce numeric, and call .asfreq('MS').ffill().",
                "df['DATE'] = pd.to_datetime(df[date_col])\ns = pd.to_numeric(df[val_col], errors='coerce').dropna().astype(float).asfreq('MS').ffill()",
            ),
            (
                "Hint 3 — Slicing & Return Keys",
                "Slice using s.loc[pd.Timestamp(start_date):] and return a dict with exact keys 'indpro', 'rsafs', 'cpi', 'oil'.",
                "return s.loc[pd.Timestamp(start_date):]",
            ),
        ],
    },
    "diagnose_stationarity": {
        "title": "Task 2a: Complementary Stationarity Diagnostics (diagnose_stationarity)",
        "signature": "def diagnose_stationarity(series: pd.Series, regression: str = 'c') -> Dict[str, object]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "ADF has a unit-root null (p < 0.05 means stationary), whereas KPSS has a stationarity null (p >= 0.05 means stationary). Always check both!",
                None,
            ),
            (
                "Hint 2 — Running Both Tests",
                "Call adfuller(clean, regression=regression, autolag='AIC') and kpss(clean, regression=regression, nlags='auto') inside a warnings filter.",
                "adf_stat, adf_p = float(adf_res[0]), float(adf_res[1])\nkpss_stat, kpss_p = float(kpss_res[0]), float(kpss_res[1])",
            ),
            (
                "Hint 3 — Differencing Recommendation",
                "Set is_stationary_adf = (adf_p < 0.05), is_stationary_kpss = (kpss_p >= 0.05), and recommended_d = 0 if both are True else 1.",
                "recommended_d = 0 if (is_stat_adf and is_stat_kpss) else 1",
            ),
        ],
    },
    "apply_differencing": {
        "title": "Task 2b: Seasonal & Ordinary Differencing (apply_differencing)",
        "signature": "def apply_differencing(series: pd.Series, d: int = 1, D: int = 0, m: int = 12) -> pd.Series",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Apply D seasonal differences (lag m) followed by d ordinary differences (lag 1) to remove seasonal cycles and stochastic trends.",
                None,
            ),
            (
                "Hint 2 — Validation & Loop",
                "Raise ValueError if d < 0, D < 0, or m < 1. Apply out = out.diff(m) D times and out = out.diff(1) d times.",
                "for _ in range(D): out = out.diff(m)\nfor _ in range(d): out = out.diff(1)",
            ),
            (
                "Hint 3 — Clean Return",
                "Drop the initial NaN burn-in rows with .dropna() before returning.",
                "return out.dropna()",
            ),
        ],
    },
    "fit_ets_forecast": {
        "title": "Task 3: State-Space Exponential Smoothing (fit_ets_forecast)",
        "signature": "def fit_ets_forecast(train: pd.Series, steps: int = 12, error: str = 'add', trend: Optional[str] = 'add', damped_trend: bool = True, seasonal: Optional[str] = None, seasonal_periods: Optional[int] = None)",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Fit statsmodels ETSModel on the training window only, optionally damping the trend (phi) so long-horizon forecasts do not explode linearly.",
                None,
            ),
            (
                "Hint 2 — ETSModel Guardrails",
                "ETSModel raises an error if damped_trend=True when trend=None, or if seasonal_periods is passed when seasonal=None. Guard both arguments!",
                "use_damped = damped_trend if trend is not None else False\nperiods = seasonal_periods if seasonal is not None else None",
            ),
            (
                "Hint 3 — Fit & Forecast",
                "Call fitted = model.fit(disp=False) and wrap fitted.forecast(steps=steps) in a named pd.Series.",
                "return fitted, pd.Series(fitted.forecast(steps=steps), name='ets_forecast')",
            ),
        ],
    },
    "fit_sarimax_forecast": {
        "title": "Task 4a: Box-Jenkins SARIMAX Fitter (fit_sarimax_forecast)",
        "signature": "def fit_sarimax_forecast(train: pd.Series, steps: int = 12, order=(1,1,1), seasonal_order=(0,0,0,0), exog_train=None, exog_future=None)",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Fit statsmodels SARIMAX for ARIMA, seasonal SARIMA, or dynamic regression (ARIMAX) with optional exogenous regressors.",
                None,
            ),
            (
                "Hint 2 — Model Instantiation",
                "Pass train.astype(float), exog=exog_train, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False.",
                "model = SARIMAX(train.astype(float), exog=exog_train, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)",
            ),
            (
                "Hint 3 — Forecast With Exog",
                "Fit with disp=False inside a warning filter and call fitted.forecast(steps=steps, exog=exog_future).",
                "return fitted, pd.Series(fitted.forecast(steps=steps, exog=exog_future), name='sarimax_forecast')",
            ),
        ],
    },
    "select_arima_order_grid": {
        "title": "Task 4b: ARIMA Information-Criterion Grid Search (select_arima_order_grid)",
        "signature": "def select_arima_order_grid(train: pd.Series, p_range=(0,1,2), d=1, q_range=(0,1,2), criterion='bic') -> Dict[str, object]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Evaluate candidate (p, d, q) combinations on train only, ranking them by AIC or BIC to compare against manual ACF/PACF selection.",
                None,
            ),
            (
                "Hint 2 — Safe Fitting Loop",
                "Loop over p in p_range and q in q_range, call fit_sarimax_forecast(train, steps=1, order=(p, d, q)) inside try/except, and record aic, bic, score, and converged.",
                "score = float(getattr(fitted, criterion))",
            ),
            (
                "Hint 3 — Sorting & Output Dict",
                "Sort results_df ascending by 'score', extract best_row = results_df.iloc[0], and return {'best_order', 'best_score', 'results_table'}.",
                "return {'best_order': tuple(best_row['order']), 'best_score': float(best_row['score']), 'results_table': results_df}",
            ),
        ],
    },
    "audit_model_summary": {
        "title": "Task 4c: Forecast-Relevant Summary Audit (audit_model_summary)",
        "signature": "def audit_model_summary(fitted_model: Any, nlags: int = 12) -> Dict[str, object]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Extract the exact diagnostics that matter for forecasting: AIC, BIC, residual variance sigma2, Ljung-Box Q* white-noise test, and optimizer convergence.",
                None,
            ),
            (
                "Hint 2 — Ljung-Box Test",
                "Extract resid = pd.Series(fitted_model.resid).dropna().astype(float) and run acorr_ljungbox(resid, lags=[eff_lag], return_df=True).",
                "lb = acorr_ljungbox(resid, lags=[eff_lag], return_df=True)\nlb_stat, lb_p = float(lb['lb_stat'].iloc[0]), float(lb['lb_pvalue'].iloc[0])",
            ),
            (
                "Hint 3 — White-Noise & Convergence Flags",
                "Set is_white_noise = bool(lb_p > 0.05) and read converged from fitted_model.mle_retvals.get('converged', True) if available.",
                "is_white_noise = bool(lb_p > 0.05)",
            ),
        ],
    },
    "fit_dynamic_regression_arimax": {
        "title": "Task 5: Dynamic Regression with ARIMA Errors (fit_dynamic_regression_arimax)",
        "signature": "def fit_dynamic_regression_arimax(y_train: pd.Series, x_train: pd.DataFrame, x_future: pd.DataFrame, order=(1,0,1))",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Predict stationary inflation growth using strictly causal lagged oil shocks while modeling residual serial dependence with ARIMA errors.",
                None,
            ),
            (
                "Hint 2 — Causality Assertions",
                "Assert y_train.index.equals(x_train.index) and y_train.index.is_monotonic_increasing before fitting so misaligned inputs fail loudly.",
                "assert y_train.index.equals(x_train.index)\nassert y_train.index.is_monotonic_increasing",
            ),
            (
                "Hint 3 — Delegate to SARIMAX",
                "Call fit_sarimax_forecast(train=y_train, steps=len(x_future), order=order, exog_train=x_train, exog_future=x_future).",
                "return fit_sarimax_forecast(train=y_train, steps=len(x_future), order=order, exog_train=x_train, exog_future=x_future)",
            ),
        ],
    },
    "walk_forward_classical_benchmark": {
        "title": "Task 6: Identical Walk-Forward Showdown (walk_forward_classical_benchmark)",
        "signature": "def walk_forward_classical_benchmark(series: pd.Series, ets_kwargs=None, arima_order=(1,1,1), seasonal_order=(0,0,0,0), n_splits=6, train_window=180, horizon=3)",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Evaluate Naive, ETS, and ARIMA/SARIMA on the exact same expanding forecast origins and horizons so RMSE, MAE, and MASE are strictly apples-to-apples.",
                None,
            ),
            (
                "Hint 2 — Inside Each Origin",
                "Using only y_train = s_clean.iloc[:origin], compute Naive = np.full(horizon, y_train.iloc[-1]), fit ETS via fit_ets_forecast, and fit ARIMA via fit_sarimax_forecast.",
                "_, f_ets = fit_ets_forecast(y_train, steps=horizon, **ets_kwargs)\n_, f_arima = fit_sarimax_forecast(y_train, steps=horizon, order=arima_order, seasonal_order=seasonal_order)",
            ),
            (
                "Hint 3 — Error Collection & MASE",
                "Append (y_test - forecast) errors for each model and compute rmse, mae, and mase = mae / q_scale using the pre-computed in-sample Naive step q_scale.",
                "errs['ets'].extend((y_test - np.asarray(f_ets, dtype=float)).tolist())",
            ),
        ],
    },
    "q1_arima_vs_ets_walk_forward": {
        "title": "Task 7 (Q1): Comparing ARIMA and ETS on Identical Walk-Forward Splits",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — Identical Splits",
                "Explain why both ETS and ARIMA must be refit strictly on the same expanding training windows and scored on the exact same future dates.",
                None,
            ),
            (
                "Hint 2 — Structural Contrast",
                "Contrast ETS (state-space level, damped trend, seasonality) with ARIMA (differencing and lagged autocorrelation/MA structure).",
                None,
            ),
            (
                "Hint 3 — Empirical Decision",
                "Explain that neither model dominates universally, so we report out-of-sample RMSE/MAE/MASE and run Diebold-Mariano before selecting a winner.",
                None,
            ),
        ],
    },
    "q2_arima_order_and_auto_pitfalls": {
        "title": "Task 7 (Q2): Choosing ARIMA Order & What Automatic Selection Hides",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — Identification Workflow",
                "Describe combining ADF/KPSS for d, ACF/PACF cutoffs for candidate (p, q), and AICc/BIC comparison plus residual checks.",
                None,
            ),
            (
                "Hint 2 — What Auto-Selection Hides",
                "Mention over-parameterization, near-canceling AR/MA roots, non-converged MLE fits, structural breaks, and models whose residuals still fail Ljung-Box.",
                None,
            ),
            (
                "Hint 3 — Guardrail",
                "Conclude that AIC/BIC is only a shortlist tool—always audit residual white noise and verify out-of-sample walk-forward accuracy.",
                None,
            ),
        ],
    },
    "q3_arima_summary_table_forecasting": {
        "title": "Task 7 (Q3): Which Parts of an ARIMA Summary Table Matter for Forecasting",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — What Matters Most",
                "Highlight Ljung-Box Q* (residual autocorrelation), AIC/BIC (comparing same-d models), sigma2 (interval width), and convergence status.",
                None,
            ),
            (
                "Hint 2 — What Matters Less",
                "Explain why individual AR/MA coefficient t-stats and p-values are often unreliable under collinear lag roots and should not drive mechanical dropping.",
                None,
            ),
            (
                "Hint 3 — Final Test",
                "Note that in-sample summary tables never replace out-of-sample walk-forward evaluation on unseen forecast origins.",
                None,
            ),
        ],
    },
}


def list_hints() -> None:
    """
    Print all available Workshop 06 problem keys and titles.

    :return: None
    :rtype: None
    """
    print(f"\n{BOLD}{BLUE}Workshop 06 — Available Problems (3 Progressive Hints Each){RESET}")
    print(f"{DIM}{'─' * 68}{RESET}")
    for key, info in HINTS.items():
        print(f"  {CYAN}{key:<35}{RESET} {info['title']}")
    print(f"\n{DIM}Usage: hint('<problem_key>') or hint('<problem_key>', level=1){RESET}\n")


def hint(problem: str, level: Optional[int] = None) -> None:
    """
    Display three progressive hints (or up to ``level``) for a Workshop 06 problem.

    :param problem: Problem key from ``HINTS`` (e.g., ``"fit_ets_forecast"``).
    :type problem: str
    :param level: Optional maximum hint level to reveal (``1``, ``2``, or ``3``); ``None`` shows all 3.
    :type level: Optional[int]
    :return: None
    :rtype: None
    :raises ValueError: If ``level`` is provided and not in ``{1, 2, 3}``.
    """
    if problem not in HINTS:
        print(f"{YELLOW}Unknown problem '{problem}'. Available keys:{RESET}")
        list_hints()
        return

    if level is not None and level not in (1, 2, 3):
        raise ValueError(f"Hint level must be 1, 2, or 3; got {level}.")

    info = HINTS[problem]
    hints_list: List[Tuple[str, str, Optional[str]]] = info["hints"]
    max_idx = 3 if level is None else level

    print(f"\n{BOLD}{BLUE}{info['title']}{RESET}")
    print(f"{DIM}Signature: {info['signature']}{RESET}")
    print(f"{DIM}{'─' * 68}{RESET}")
    for label, text, snippet in hints_list[:max_idx]:
        print(f"  {GREEN}{BOLD}{label}:{RESET} {text}")
        if snippet:
            for line in snippet.splitlines():
                print(f"      {CYAN}{line}{RESET}")
    print()


def main() -> None:
    """
    Parse CLI arguments and display requested Workshop 06 hints.

    :return: None
    :rtype: None
    """
    parser = argparse.ArgumentParser(description="Progressive hints for ML II Workshop 06")
    parser.add_argument("--list", action="store_true", help="List all available problem keys")
    parser.add_argument("--task", type=str, help="Problem key to display hints for")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], help="Reveal hints up to level 1, 2, or 3")
    parser.add_argument("--all", action="store_true", help="Display hints for all problems")
    args = parser.parse_args()

    if args.list or (not args.task and not args.all):
        list_hints()
        return

    if args.all:
        for key in HINTS:
            hint(key, level=args.level)
        return

    hint(args.task, level=args.level)


if __name__ == "__main__":
    main()

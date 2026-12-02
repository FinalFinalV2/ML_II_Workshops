#!/usr/bin/env python3
"""
Step-by-step progressive hints for Workshop 05: Regression, Lagged Predictors & Forecast Combinations.

Provides exactly three progressive hints per problem (Intuition, Formula/API, and
Implementation/Pitfalls) for all nine coding problems and three syllabus clinic questions.

Usage (Terminal):
    ``python hints.py --list``
    ``python hints.py --task <name> [--level 1|2|3]``
    ``python hints.py --all``

Usage (Jupyter Notebook):
    ``from hints import hint, list_hints``
    ``list_hints()``
    ``hint("create_lagged_matrix")``
    ``hint("create_lagged_matrix", level=1)``
"""

import argparse
import sys
from typing import Any, Dict, List, Optional, Tuple

BLUE = "\033[94m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


HINTS: Dict[str, Dict[str, Any]] = {
    "load_macro_data": {
        "title": "Task 1: Macroeconomic Data Ingestion (load_macro_data)",
        "signature": "def load_macro_data() -> Dict[str, pd.Series]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Read each FRED CSV (CPIAUCSL, MCOILWTICO, RSAFS, UNRATE) into a clean 1D monthly pandas Series with a strictly monotonic DatetimeIndex.",
                None,
            ),
            (
                "Hint 2 — Parsing & Frequency",
                "Handle both 'observation_date' and 'DATE' column names, coerce values with pd.to_numeric(..., errors='coerce').dropna(), sort chronologically, and call .asfreq('MS').",
                "df['DATE'] = pd.to_datetime(df[date_col])\ndf = df.set_index('DATE').sort_index()",
            ),
            (
                "Hint 3 — Edge Cases & Return Shape",
                "RSAFS.csv may name its value column 'RSAFSNA' or 'RSAFS'; check the header first. Return a dict with exact keys 'cpi', 'oil', 'rsafs', 'unrate'.",
                "return {'cpi': ..., 'oil': ..., 'rsafs': ..., 'unrate': ...}",
            ),
        ],
    },
    "compute_aicc": {
        "title": "Task 2a: Finite-Sample Corrected AIC (compute_aicc)",
        "signature": "def compute_aicc(ss_res: float, n_obs: int, n_params: int) -> float",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "AICc penalizes in-sample residual sum of squares for parameter count and adds a small-sample correction so extra Fourier harmonics cannot overfit short series.",
                None,
            ),
            (
                "Hint 2 — Exact Formula",
                "With k = n_params slope coefficients, total estimated parameters are p_total = k + 2 (k slopes + intercept + error variance). Compute AIC = n * ln(ss_res / n) + 2 * p_total.",
                "aic = n_obs * np.log(ss_res / n_obs) + 2 * (n_params + 2)",
            ),
            (
                "Hint 3 — Guardrail & Correction",
                "Guard against small samples where denom = n_obs - n_params - 3 <= 0 by returning float(np.inf). Otherwise add 2 * p_total * (p_total + 1) / denom.",
                "if denom <= 0:\n    return float(np.inf)\nreturn float(aic + (2 * p_total * (p_total + 1)) / denom)",
            ),
        ],
    },
    "build_trend_and_fourier_features": {
        "title": "Task 2b: Trends, Splines & Fourier Harmonics (build_trend_and_fourier_features)",
        "signature": "def build_trend_and_fourier_features(series: pd.Series, trend_type: str = 'linear', K: int = 1, knot_date: Optional[pd.Timestamp] = None) -> pd.DataFrame",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Build a deterministic design matrix indexed identically to series: a linear time counter t = 1..n, an optional hinge spline after knot_date, and K annual sine/cosine pairs.",
                None,
            ),
            (
                "Hint 2 — Piecewise Spline Hinge",
                "For trend_type == 'piecewise' and knot_date is not None, locate the 1-based position tau of the first index >= knot_date and add spline_knot = max(0, t - tau).",
                "tau = np.where(series.index >= pd.Timestamp(knot_date))[0][0] + 1\nfeat['spline_knot'] = np.maximum(0.0, t - tau)",
            ),
            (
                "Hint 3 — Fourier Harmonics (m = 12)",
                "Loop k from 1 to K (inclusive) and create columns sin_{k} and cos_{k} using angular frequency 2 * pi * k * t / 12.0.",
                "for k in range(1, K + 1):\n    feat[f'sin_{k}'] = np.sin(2.0 * np.pi * k * t / 12.0)\n    feat[f'cos_{k}'] = np.cos(2.0 * np.pi * k * t / 12.0)",
            ),
        ],
    },
    "create_lagged_matrix": {
        "title": "Task 3a: Causal Lag Matrix (create_lagged_matrix)",
        "signature": "def create_lagged_matrix(target: pd.Series, predictor: pd.Series, lags: Optional[List[int]] = None, drop_na: bool = True) -> Tuple[pd.DataFrame, pd.Series]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Each row t in X may only depend on predictor observations from strictly earlier timestamps t - l (l >= 1), preventing ex-post look-ahead leakage.",
                None,
            ),
            (
                "Hint 2 — Validation & Positive Shifts",
                "Raise ValueError if any lag < 1. Use predictor.shift(l) (positive integer) and name columns '{predictor.name}_lag{l}'.",
                "for l in lags:\n    if l < 1: raise ValueError(...)\n    df[f'{predictor.name}_lag{l}'] = predictor.shift(l)",
            ),
            (
                "Hint 3 — Burn-in Alignment",
                "Combine target and lagged columns into one DataFrame before calling dropna() when drop_na=True, then split back into (X, y) so indices match identically.",
                "if drop_na:\n    df = df.dropna()\nreturn df.drop(columns=['target']), df['target']",
            ),
        ],
    },
    "verify_causal_alignment": {
        "title": "Task 3b: Leak-Audit Assertion (verify_causal_alignment)",
        "signature": "def verify_causal_alignment(X: pd.DataFrame, y: pd.Series) -> bool",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Act as a defensive gatekeeper: fail loudly with AssertionError if X and y are misaligned, unsorted, or carry suspicious lead/future column names.",
                None,
            ),
            (
                "Hint 2 — Index & Chronology Checks",
                "Assert X.index.equals(y.index) and X.index.is_monotonic_increasing so rows line up 1-to-1 in chronological order.",
                "assert X.index.equals(y.index)\nassert X.index.is_monotonic_increasing",
            ),
            (
                "Hint 3 — Column Name Audit",
                "Scan every column name in X.columns (lowercased) for 'future', 'lead', or 'shift(-' and raise AssertionError if found; otherwise return True.",
                "if any(tok in str(col).lower() for tok in ('future', 'lead', 'shift(-')):\n    raise AssertionError(f'Look-ahead detected: {col}')\nreturn True",
            ),
        ],
    },
    "run_durbin_watson": {
        "title": "Task 4a: Durbin-Watson Statistic (run_durbin_watson)",
        "signature": "def run_durbin_watson(residuals: np.ndarray) -> float",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Durbin-Watson measures first-order residual autocorrelation: DW ~ 2*(1 - rho_1), so white noise gives ~2.0 while persistent positive autocorrelation gives < 1.0 (near 0 for random walks).",
                None,
            ),
            (
                "Hint 2 — Vectorized Formula",
                "Flatten residuals to a 1D float array e, compute first differences np.diff(e), and divide sum of squared differences by sum of squared residuals.",
                "e = np.asarray(residuals, dtype=float).flatten()\ndw = np.sum(np.diff(e) ** 2) / np.sum(e ** 2)",
            ),
            (
                "Hint 3 — Return Type",
                "Cast the scalar result explicitly to Python float before returning.",
                "return float(dw)",
            ),
        ],
    },
    "run_breusch_godfrey_test": {
        "title": "Task 4b: Breusch-Godfrey LM Test (run_breusch_godfrey_test)",
        "signature": "def run_breusch_godfrey_test(residuals: np.ndarray, X: np.ndarray, nlags: int = 4) -> Dict[str, object]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Unlike Durbin-Watson (lag 1 only), Breusch-Godfrey tests joint serial correlation up to lag p by regressing residuals e_t on original regressors X and e_{t-1}..e_{t-p}.",
                None,
            ),
            (
                "Hint 2 — Auxiliary Regression",
                "Build an (n, nlags) matrix of lagged residuals, stack horizontally with X, drop the first nlags burn-in rows, and solve OLS with np.linalg.lstsq to compute auxiliary R^2.",
                "X_aux = np.column_stack([X, e_lags])[nlags:]\nbeta_aux = np.linalg.lstsq(X_aux, e[nlags:], rcond=None)[0]",
            ),
            (
                "Hint 3 — LM Statistic & Chi-Square p-Value",
                "Compute LM = (n - nlags) * R^2_aux and p_value = 1 - stats.chi2.cdf(LM, df=nlags). Return dict with keys 'lm_stat', 'p_value', and 'has_serial_correlation'.",
                "lm_stat = float((n - nlags) * r2_aux)\np_val = float(1.0 - stats.chi2.cdf(lm_stat, df=nlags))",
            ),
        ],
    },
    "bates_granger_combination": {
        "title": "Task 5a: Forecast Combination Weights (bates_granger_combination)",
        "signature": "def bates_granger_combination(forecasts: Dict[str, float], historical_errors: Dict[str, float], method: str = 'equal') -> Tuple[float, Dict[str, float]]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Combine M point forecasts either equally (1/M) or via Bates-Granger inverse-variance weights proportional to 1 / MSE_m using pre-origin training errors.",
                None,
            ),
            (
                "Hint 2 — Weight Computation",
                "For method=='equal', w = np.ones(M) / M. For method=='inverse_variance', compute inv_mse = 1.0 / np.maximum(mse_vec, 1e-8) and normalize w = inv_mse / np.sum(inv_mse).",
                "inv_mse = 1.0 / np.maximum(mse_vec, 1e-8)\nw = inv_mse / np.sum(inv_mse)",
            ),
            (
                "Hint 3 — Output Format",
                "Raise ValueError for unknown methods. Compute comb_val = float(np.dot(w, f_vec)) and return (comb_val, {k: float(w[i]) for i, k in enumerate(keys)}).",
                "return float(np.dot(w, f_vec)), {k: float(w[i]) for i, k in enumerate(keys)}",
            ),
        ],
    },
    "walk_forward_ensemble_evaluation": {
        "title": "Task 5b: Walk-Forward Ensemble Evaluation (walk_forward_ensemble_evaluation)",
        "signature": "def walk_forward_ensemble_evaluation(target: pd.Series, predictor: pd.Series, n_splits: int = 5, train_window: int = 80, test_horizon: int = 1) -> Dict[str, float]",
        "hints": [
            (
                "Hint 1 — Intuition & Goal",
                "Simulate real-time expanding-window forecasting across n_splits origins so Naive, AR(1), Dynamic OLS, Equal Ensemble, and Inverse-Variance Ensemble are scored strictly out-of-sample.",
                None,
            ),
            (
                "Hint 2 — Strict Pre-Origin Fitting",
                "At each split_origin = train_window + s * split_size, fit AR(1) and Dynamic OLS (lag-1 target + lag-1 predictor) using ONLY iloc[:split_origin], and compute training MSEs from in-sample residuals.",
                "y_train = target.iloc[:split_origin]\ny_test = target.iloc[split_origin:split_origin + test_horizon].values[0]",
            ),
            (
                "Hint 3 — Combination & RMSE Return",
                "Pass forecasts and training MSEs into bates_granger_combination for 'equal' and 'inverse_variance', store squared test errors, and return {model: sqrt(mean(sq_errors))} for keys 'naive', 'ar_p', 'dynamic_ols', 'ensemble_equal', 'ensemble_inv_var'.",
                "return {k: float(np.sqrt(np.mean(v))) for k, v in errors.items()}",
            ),
        ],
    },
    "q1_lag_shift_direction": {
        "title": "Task 6 (Q1): Lagged Predictors & Shift Direction",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — Key Mechanism",
                "Explain how pd.Series.shift(k) with k >= 1 moves past observations down to row t so features use t-k.",
                None,
            ),
            (
                "Hint 2 — The Leakage Failure",
                "Explain what shift(-k) does: it pulls future t+k values backward into row t, creating look-ahead leakage.",
                None,
            ),
            (
                "Hint 3 — Empirical Symptom",
                "Connect to deployment: backtest R^2 looks artificially high, then collapses live when future values are unavailable.",
                None,
            ),
        ],
    },
    "q2_combination_weights_leakage": {
        "title": "Task 6 (Q2): Choosing Combination Weights Without Peeking",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — Causal Estimation Window",
                "State that weights must be estimated strictly on historical training sets or pre-origin validation folds.",
                None,
            ),
            (
                "Hint 2 — Inverse-Variance Rule",
                "Explain that each model's historical MSE is computed strictly prior to forecast origin T.",
                None,
            ),
            (
                "Hint 3 — Why Holdout Peeking Fails",
                "Explain that using holdout test errors to tune weights leaks future accuracy and biases evaluation.",
                None,
            ),
        ],
    },
    "q3_residual_autocorrelation": {
        "title": "Task 6 (Q3): Residual Autocorrelation Before Trusting Standard Errors",
        "signature": "Written Response (Markdown Cell)",
        "hints": [
            (
                "Hint 1 — Diagnostic Tests",
                "Name the Durbin-Watson statistic, Breusch-Godfrey LM test, and residual ACF inspection.",
                None,
            ),
            (
                "Hint 2 — Inference Failure",
                "Explain that serial correlation violates Gauss-Markov independence, underestimating OLS standard errors and inflating t-statistics (Granger-Newbold trap).",
                None,
            ),
            (
                "Hint 3 — Modeling Remedy",
                "Note that autocorrelated residuals signal unmodeled dynamics that call for lagged predictors or ARIMA error terms.",
                None,
            ),
        ],
    },
}


def list_hints() -> None:
    """
    Print all available Workshop 05 problem keys and titles.

    :return: None
    :rtype: None
    """
    print(f"\n{BOLD}{BLUE}Workshop 05 — Available Problems (3 Progressive Hints Each){RESET}")
    print(f"{DIM}{'─' * 68}{RESET}")
    for key, info in HINTS.items():
        print(f"  {CYAN}{key:<35}{RESET} {info['title']}")
    print(f"\n{DIM}Usage: hint('<problem_key>') or hint('<problem_key>', level=1){RESET}\n")


def hint(problem: str, level: Optional[int] = None) -> None:
    """
    Display three progressive hints (or up to ``level``) for a Workshop 05 problem.

    :param problem: Problem key from ``HINTS`` (e.g., ``"create_lagged_matrix"``).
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
    Parse CLI arguments and display requested Workshop 05 hints.

    :return: None
    :rtype: None
    """
    parser = argparse.ArgumentParser(description="Progressive hints for ML II Workshop 05")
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

# Workshop 06: Classical Benchmarks — ETS, ARIMA, SARIMA & ARIMAX

Welcome to **Workshop 06** of *Machine Learning II: Forecasting Economic Time Series* at Lazarski University.

In this full 2-hour hands-on workshop, you will build, audit, and benchmark the classical econometric forecasting toolkit in pure Python (`statsmodels`): **Exponential Smoothing (`ETSModel`)**, **ARIMA / SARIMA (`SARIMAX`)**, **information-criterion order selection & summary auditing**, **Dynamic Regression with ARIMA Errors (`ARIMAX`)**, and **identical walk-forward cross-validation** across real FRED macroeconomic series.

---

## 🎯 Learning Objectives

By the end of this workshop, you will be able to:

1. **Diagnose Stationarity & Apply Differencing:** Run Augmented Dickey-Fuller (ADF) and KPSS tests jointly to distinguish trend-stationary, difference-stationary, and stationary macroeconomic series, and apply first (`d=1`) and seasonal (`D=1, s=12`) differencing cleanly.
2. **Fit & Forecast with State-Space ETS:** Specify and fit `statsmodels.tsa.exponential_smoothing.ets.ETSModel` with damped additive trends (`ETS(A,Ad,N)`) on Industrial Production (`INDPRO`) and damped trend + multiplicative seasonality (`ETS(A,Ad,M)`) on Retail Sales (`RSAFS`), extracting point forecasts and prediction intervals.
3. **Fit ARIMA / SARIMA & Audit Output Summaries:** Fit `SARIMAX(p,d,q)(P,D,Q,s)` models, run a safe AIC/BIC grid search over `(p, q)` orders, and audit forecast-relevant diagnostics (`AIC`, `BIC`, Ljung-Box white-noise $p$-value, Jarque-Bera normality $p$-value, residual standard deviation, and convergence flag).
4. **Model Dynamic Regression with ARIMA Errors (`ARIMAX`):** Regress monthly US CPI inflation (`CPIAUCSL` YoY %) on lagged WTI oil price shocks (`MCOILWTICO` YoY %) with ARIMA errors (`SARIMAX` with `exog`), demonstrating how ARIMA disturbances cure serially correlated OLS residuals.
5. **Run an Identical Walk-Forward Classical Showdown:** Evaluate Naive / Seasonal Naive, ETS, and ARIMA/SARIMA on the exact same expanding-window walk-forward splits using RMSE and MASE without any look-ahead leakage.

---

## 📁 Repository Structure

```
workshop_06_classical_benchmarks/
├── README.md                          <- This briefing document
├── hints.py                           <- Progressive 3-level hint CLI for all 12 tasks/questions
├── data/
│   ├── CPIAUCSL.csv                   <- US Headline Consumer Price Index (Monthly, FRED)
│   ├── INDPRO.csv                     <- US Industrial Production Index (Monthly, FRED)
│   ├── MCOILWTICO.csv                 <- WTI Crude Oil Spot Price (Monthly, FRED)
│   └── RSAFS.csv                      <- US Retail and Food Services Sales (Monthly, FRED)
├── student/
│   ├── hints.py                       <- Copy of hint CLI accessible from student/
│   └── workshop_06.ipynb              <- Student assignment notebook to complete
└── tests/
    ├── nb_loader.py                   <- Notebook execution & module extractor
    └── test_workshop_06.py            <- Automated autograding test suite (100 pts)
```

---

## 💡 Progressive Hints

Stuck on a function or conceptual question? Every coding task and practical question has **3 progressive hint levels** (conceptual nudge → API/formula pointer → near-complete skeleton):

```bash
python workshop_06_classical_benchmarks/hints.py --list
python workshop_06_classical_benchmarks/hints.py --task fit_ets_forecast --level 1
```

---

## 🧪 Autograding & Local Testing

You can run the test suite locally in your terminal at any time:

```bash
# Run tests from the workshop root:
pytest workshop_06_classical_benchmarks/tests/test_workshop_06.py -v

# Or via Makefile:
make test-06
```

### Test Breakdown (100 Points Total)
- **Test 1 (10 pts):** `test_01_load_classical_data` — Datetime index monotonicity, monthly frequency (`MS`), `RSAFSNA` column handling, and clean derived YoY inflation/oil series.
- **Test 2 (15 pts):** `test_02_stationarity_and_differencing` — ADF & KPSS diagnostics (`diagnose_stationarity`) and non-seasonal/seasonal differencing (`apply_differencing`).
- **Test 3 (15 pts):** `test_03_ets_state_space_forecast` — State-space `ETSModel` fitting, forecast horizons, finite prediction intervals, and non-seasonal vs. seasonal specifications.
- **Test 4 (15 pts):** `test_04_sarimax_grid_and_audit` — `SARIMAX` forecasting, BIC/AIC grid search (`select_arima_order_grid`), and forecast-relevant summary audit (`audit_model_summary`).
- **Test 5 (15 pts):** `test_05_dynamic_regression_arimax` — Causal lagged oil-shock `ARIMAX` modeling and white-noise residual improvement over static OLS.
- **Test 6 (20 pts):** `test_06_walk_forward_classical_benchmark` — Identical walk-forward splits comparing Naive, ETS, and ARIMA/SARIMA by RMSE and MASE without look-ahead leakage.
- **Test 7 (10 pts):** `test_07_answers_to_practical_questions` — Comprehensive answers to the 3 verbatim syllabus practical questions.

---

## ⚖️ Rules & Policies
- **Strict Python Only:** Zero R code or packages (`fable`, `tsibble`, `forecast`). Everything is implemented in `pandas`, `numpy`, `scipy`, `statsmodels`, and `matplotlib`.
- **Zero Information Leakage:** All models, differencing, exogenous predictors, and walk-forward MASE scaling denominators must be computed strictly on training folds; never peek at holdout test observations.

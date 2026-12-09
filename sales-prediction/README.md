# Sales Prediction (`sales-prediction`)

Part of the **Syed-HS/OIBSIP** repository, developed in VS Code using modular `.py` scripts (`src/eda.py`, `src/train.py`, `app.py`, `tests/test_sales_model.py`) and an isolated `.venv` virtual environment.

## Project Structure
- `sales-prediction/advertising.csv` — Default advertising spend (`TV`, `Radio`, `Newspaper`) and `Sales` dataset.
- `sales-prediction/src/eda.py` — Validates required columns (`TV`, `Radio`, `Newspaper`, `Sales`), prints summary statistics/missing/duplicate checks, and saves pairplot, scatter plots, and correlation heatmap to `outputs/`.
- `sales-prediction/src/train.py` — Trains `LinearRegression`, `RandomForestRegressor`, and a `PolynomialFeatures(degree=2)` + `LinearRegression` pipeline on a train/test split, evaluates `MAE`, `RMSE`, and `R²`, saves `outputs/residuals.png`, and summarizes channel impact.
- `sales-prediction/app.py` — FastAPI service with `CORSMiddleware`, `/health`, `/predict`, and `/` serving `web/index.html`.
- `sales-prediction/web/index.html` — Static frontend form wired to `POST /predict` on the backend API.
- `sales-prediction/tests/test_sales_model.py` — `pytest` suite verifying data loading, column validation, model training, metrics, and residual plot output.

## Live Deployment
- **Service & Static UI (Render):** `https://sales-prediction-ab3b.onrender.com/`
- **Health Check:** `GET /health`
- **Prediction Endpoint:** `POST /predict` (`{"tv": 150.0, "radio": 25.0, "newspaper": 20.0}`)
- **Interactive API Docs:** `GET /docs`

## Modeling & Diagnostics Notes
- **Channel Impact:** Compare raw `LinearRegression` coefficients against standardized effects (`|coef * std|`) and `RandomForestRegressor` feature importances, accounting for spend scale differences across channels and potential feature collinearity.
- **Residual Diagnostics:** Inspect `outputs/residuals.png` (`actual - predicted` vs. predicted `Sales`) to check for zero-centered scatter versus non-linear patterns or variance changes across spend levels.

## Local Setup & Execution (PowerShell)
```powershell
cd C:\Users\Shah\oibsip-repo\Sales-Predction\sales-prediction
python -m src.eda
python -m src.train
python -m pytest
uvicorn app:app --reload

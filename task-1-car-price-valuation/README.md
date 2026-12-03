# Used Car Price Valuation System

End-to-end used car price valuation system using a scikit-learn `Ridge` (`log1p` target) pipeline, `FastAPI` backend (`GET /health`, `POST /predict`), browser UI, and `pytest` suite.

## Metrics
- **MAE:** ₹266,025
- **RMSE:** ₹976,940
- **R²:** 0.6439

## Run Locally
1. Install dependencies: `pip install -r requirements.txt`
2. Run tests: `pytest -v`
3. Start server: `uvicorn backend.main:app --reload`
4. Open `http://127.0.0.1:8000` for the UI or `http://127.0.0.1:8000/docs` for API docs.

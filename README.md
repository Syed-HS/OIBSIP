# OIBSIP — Oasis Infobyte Internship Projects

## Task 1: Car Price Valuation API & Web App
- **Live Demo:** https://oibsip-car-price-valuation.onrender.com
- **Dataset:** 9,582 cleaned listings (`reference_year: 2024`, 39 brands, 330 models in metadata)
- **Model:** Ridge Regression (`log1p` target transform, `v1.0.0`)
- **Evaluation Metrics:** MAE ₹266,025 | RMSE ₹976,940 | R² 0.6439
- **Endpoints:** `GET /health`, `POST /predict`

### Local Run & Tests
```powershell
cd task-1-car-price-valuation
python -m pip install -r requirements.txt
python -m pytest -v
python -m uvicorn backend.main:app --reload

## Deployment Notes
- Keep Python and Node dependencies isolated (`requirements.txt` vs. `frontend/package.json`).
- Configure `ALLOWED_ORIGINS` for your deployed frontend origin.

- **Spam Classifier Live URL:** https://oibsip-spam-classifier.vercel.app

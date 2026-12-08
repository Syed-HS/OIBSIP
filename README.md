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

## Render Deployment

- **Platform:** Render Web Service (`render.yaml` / Render Dashboard)
- **CORS:** Configured via `ALLOWED_ORIGINS` (`*` or explicit frontend origins)[cite: 3, 4, 5]
- **Health Check:** `GET /health` returns `{"status": "ok", "model_loaded": true}`
- **Prediction Endpoint:** `POST /predict` accepts `{"message": "...", "optional_model": "..."}` and returns `prediction`, `is_spam`, `spam_probability`, `confidence_score`, and `model_used`[cite: 5]

## Live Deployment
- **Backend API (Render):** https://spam-classification-5rdt.onrender.com (`GET /health`, `POST /predict`)
- **Frontend UI:** Set `window.API_BASE_URL` to `https://spam-classification-5rdt.onrender.com` and configure `ALLOWED_ORIGINS` on Render for your frontend origin.

## Live Deployment (Render)
- Frontend (Static Site): https://spam-classifier1-b9sy.onrender.com
- Backend API (FastAPI): https://spam-classification-5rdt.onrender.com
  - Health check: `GET /health`
  - Prediction: `POST /predict`
  - API docs: `/docs`


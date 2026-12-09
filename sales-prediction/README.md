# Sales Prediction (`sales-prediction`)

Part of the **Syed-HS/OIBSIP** repository, built with modular `.py` scripts (`src/eda.py`, `src/train.py`, `app.py`, `tests/test_sales_model.py`)[cite: 4].

## Live Deployment
- **Backend API (Render):** `https://sales-prediction-ab3b.onrender.com`
- **Health Check:** `GET /health`
- **Prediction Endpoint:** `POST /predict` (`{"tv": 150.0, "radio": 25.0, "newspaper": 20.0}`)
- **Interactive Docs:** `GET /docs`
- **Static Frontend:** `web/index.html` (wired to call `POST /predict` on the Render backend)

## Local Usage (PowerShell + `.venv`)
```powershell
python -m src.eda
python -m src.train
pytest
uvicorn app:app --reload

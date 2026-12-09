from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.eda import FEATURE_COLUMNS, TARGET_COLUMN, load_and_validate_data, resolve_default_data_path

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "web" / "index.html"

app = FastAPI(
    title="Advertising Sales Prediction API",
    description="Predict Sales from TV, Radio, and Newspaper advertising spend.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

_model: Pipeline | None = None


class PredictionRequest(BaseModel):
    tv: float = Field(..., ge=0, description="TV advertising spend")
    radio: float = Field(..., ge=0, description="Radio advertising spend")
    newspaper: float = Field(..., ge=0, description="Newspaper advertising spend")


class PredictionResponse(BaseModel):
    predicted_sales: float
    model: str


def build_and_fit_model(csv_path: str | Path) -> Pipeline:
    df = load_and_validate_data(csv_path)
    X = df[list(FEATURE_COLUMNS)]
    y = df[TARGET_COLUMN]
    model = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("regressor", LinearRegression()),
        ]
    )
    model.fit(X, y)
    return model


@app.on_event("startup")
def load_model_on_startup() -> None:
    global _model
    data_path = resolve_default_data_path()
    _model = build_and_fit_model(data_path)


@app.get("/")
def root():
    if INDEX_HTML.exists():
        return FileResponse(INDEX_HTML)
    return {
        "service": "Advertising Sales Prediction API",
        "health": "/health",
        "predict": "/predict",
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_sales(payload: PredictionRequest) -> PredictionResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    features = pd.DataFrame(
        [[payload.tv, payload.radio, payload.newspaper]],
        columns=list(FEATURE_COLUMNS),
    )
    pred = float(_model.predict(features)[0])
    return PredictionResponse(
        predicted_sales=round(pred, 4),
        model="Poly2_LinearRegression",
    )

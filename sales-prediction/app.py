from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.eda import FEATURE_COLUMNS, TARGET_COLUMN, load_and_validate_data, resolve_default_data_path

app = FastAPI(
    title="Advertising Sales Prediction API",
    description="Predict Sales from TV, Radio, and Newspaper advertising spend.",
    version="1.0.0",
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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_sales(payload: PredictionRequest) -> PredictionResponse:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    features = np.array([[payload.tv, payload.radio, payload.newspaper]], dtype=float)
    pred = float(_model.predict(features)[0])
    return PredictionResponse(
        predicted_sales=round(pred, 4),
        model="Poly2_LinearRegression",
    )

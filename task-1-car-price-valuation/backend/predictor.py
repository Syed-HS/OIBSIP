from pathlib import Path
import json
from typing import Any
import joblib
import pandas as pd

from backend.schemas import PredictRequest, PredictResponse


class CarPricePredictor:
    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model: Any = None
        self.metadata: dict[str, Any] = {}

    def load(self) -> None:
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.model = joblib.load(self.model_path)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and bool(self.metadata)

    def _compute_car_age(self, payload: PredictRequest) -> float:
        if payload.car_age is not None:
            return float(payload.car_age)
        ref_year = int(self.metadata.get("reference_year", 2024))
        return float(max(0, ref_year - int(payload.year)))

    def predict(self, payload: PredictRequest) -> PredictResponse:
        if not self.is_loaded:
            raise RuntimeError("Model and metadata are not loaded.")

        car_age = self._compute_car_age(payload)
        owner_clean = payload.owner.strip().lower()
        if owner_clean in {"1", "1st", "first owner"}:
            owner_clean = "first"
        elif owner_clean in {"2", "2nd", "second owner"}:
            owner_clean = "second"

        row = pd.DataFrame(
            [
                {
                    "Brand": payload.brand.strip(),
                    "model": payload.model.strip(),
                    "car_age": car_age,
                    "km_driven": float(payload.km_driven),
                    "FuelType": payload.fuel_type.strip(),
                    "Transmission": payload.transmission.strip(),
                    "Owner": owner_clean,
                }
            ]
        )

        raw_pred = self.model.predict(row)[0]
        predicted_price = float(max(0.0, raw_pred))

        return PredictResponse(
            predicted_price=round(predicted_price, 2),
            currency_unit=str(self.metadata.get("currency_unit", "INR")),
            model_version=str(self.metadata.get("model_version", "1.0.0")),
        )

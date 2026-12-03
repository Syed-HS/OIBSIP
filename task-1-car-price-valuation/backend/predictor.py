from pathlib import Path
import json
import re
from typing import Any
import joblib
import pandas as pd

from backend.schemas import PredictRequest, PredictResponse


def _parse_owner_tier(owner_val: str) -> int:
    text = str(owner_val).lower().strip()
    if "first" in text or text == "1":
        return 1
    if "second" in text or text == "2":
        return 2
    if "third" in text or text == "3":
        return 3
    match = re.search(r"\d+", text)
    return max(1, int(match.group())) if match else 1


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

    def _resolve_year_and_age(self, payload: PredictRequest) -> tuple[int, float]:
        ref_year = int(self.metadata.get("reference_year", 2026))
        if payload.year is not None:
            year = int(payload.year)
            age = float(max(0.0, ref_year - year))
        else:
            age = float(max(0.0, payload.car_age if payload.car_age is not None else 0.0))
            year = int(max(1980, round(ref_year - age)))
        return year, age

    def predict(self, payload: PredictRequest) -> PredictResponse:
        if not self.is_loaded:
            raise RuntimeError("Model and metadata are not loaded.")

        year, age = self._resolve_year_and_age(payload)
        row = pd.DataFrame(
            [
                {
                    "Brand": payload.brand.strip(),
                    "Model": payload.model.strip(),
                    "Year": year,
                    "vehicle_age": age,
                    "car_age": age,
                    "km_driven": float(payload.km_driven),
                    "owner_tier": _parse_owner_tier(payload.owner),
                    "FuelType": payload.fuel_type.strip().title(),
                    "Transmission": payload.transmission.strip().title(),
                    "Owner": payload.owner.strip(),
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

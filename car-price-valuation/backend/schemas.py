from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    currency_unit: str = "INR"


class PredictRequest(BaseModel):
    brand: str = Field(..., min_length=1, max_length=100)
    model: str = Field(..., min_length=1, max_length=120)
    year: Optional[int] = Field(default=None, ge=1980, le=2026)
    car_age: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    km_driven: float = Field(..., ge=0.0, le=2_000_000.0)
    fuel_type: str = Field(..., min_length=1, max_length=50)
    transmission: Literal["Manual", "Automatic"]
    owner: str = Field(..., min_length=1, max_length=50)

    @model_validator(mode="after")
    def check_year_or_age(self) -> "PredictRequest":
        if self.year is None and self.car_age is None:
            raise ValueError("Provide either 'year' or 'car_age'.")
        return self


class PredictResponse(BaseModel):
    predicted_price: float
    currency_unit: str = "INR"
    model_version: str

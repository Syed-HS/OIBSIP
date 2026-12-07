from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Non-empty SMS or email message text")
    optional_model: str | None = Field(default=None, description="Optional classifier name")

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Message must not be empty or whitespace-only.")
        return value


class PredictResponse(BaseModel):
    prediction: str
    is_spam: bool
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    model_used: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

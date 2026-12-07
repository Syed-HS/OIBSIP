import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.predictor import SpamPredictorService

app = FastAPI(title="Spam vs. Ham Classifier API", version="1.0.0")

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = (
    ["*"]
    if raw_origins.strip() == "*"
    else [o.strip() for o in raw_origins.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = SpamPredictorService()


@app.on_event("startup")
def on_startup() -> None:
    if not service.is_loaded:
        service.load_artifact()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=service.is_loaded)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model artifact is unavailable.")
    try:
        result = service.predict(payload.message, payload.optional_model)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")

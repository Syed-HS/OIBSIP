from contextlib import asynccontextmanager
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.predictor import SpamPredictorService

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_CANDIDATES = [
    Path(os.getenv("ARTIFACT_PATH", "")).expanduser() if os.getenv("ARTIFACT_PATH") else None,
    ROOT_DIR / "artifacts" / "spam_pipeline.joblib",
    ROOT_DIR.parent / "artifacts" / "spam_pipeline.joblib",
    Path("artifacts/spam_pipeline.joblib"),
]


def _resolve_artifact() -> Path:
    for candidate in ARTIFACT_CANDIDATES:
        if candidate and candidate.exists():
            return candidate.resolve()
    return (ROOT_DIR / "artifacts" / "spam_pipeline.joblib").resolve()


service = SpamPredictorService(artifact_path=_resolve_artifact())


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        service.artifact_path = _resolve_artifact()
        service.load_artifact()
    except Exception:
        pass
    yield


app = FastAPI(title="Spam vs. Ham Classifier API", version="1.0.0", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS", "*")
allowed_origins = (
    ["*"]
    if raw_origins.strip() == "*"
    else [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if not service.is_loaded:
        service.artifact_path = _resolve_artifact()
        service.load_artifact()
    return HealthResponse(status="ok", model_loaded=service.is_loaded)


def _run_predict(payload: PredictRequest) -> PredictResponse:
    if not service.is_loaded:
        service.artifact_path = _resolve_artifact()
        service.load_artifact()
    if not service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model artifact is unavailable. Please train or load the model first.",
        )
    try:
        result = service.predict(payload.message, payload.optional_model)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")


@app.post("/predict", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    return _run_predict(payload)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})

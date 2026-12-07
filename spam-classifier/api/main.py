from contextlib import asynccontextmanager
import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from api.schemas import HealthResponse, PredictRequest, PredictResponse
from src.predictor import SpamClassifierService

service = SpamClassifierService()


def _try_load_service() -> None:
    if getattr(service, "is_loaded", False):
        return
    if hasattr(service, "load"):
        service.load()
    elif hasattr(service, "load_artifact"):
        service.load_artifact()


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        _try_load_service()
    except Exception:
        pass
    yield


app = FastAPI(title="Spam vs. Ham Classifier API", version="1.0.0", lifespan=lifespan)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173,*")
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=bool(getattr(service, "is_loaded", False)))


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    if not getattr(service, "is_loaded", False):
        raise HTTPException(
            status_code=503,
            detail="Model artifact is unavailable. Please train or load the model first.",
        )
    try:
        model_choice = payload.optional_model
        try:
            result = service.predict(message=payload.message, model_name=model_choice)
        except TypeError:
            result = service.predict(payload.message, model_choice)
        return PredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")


@app.exception_handler(Exception)
async def unhandled_exception_handler(_: Request, __: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})

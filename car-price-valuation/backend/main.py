from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.predictor import CarPricePredictor
from backend.schemas import HealthResponse, PredictRequest, PredictResponse

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "car_price_model.joblib"
METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = CarPricePredictor(model_path=MODEL_PATH, metadata_path=METADATA_PATH)
    try:
        predictor.load()
    except Exception:
        app.state.predictor = predictor
    else:
        app.state.predictor = predictor
    yield


app = FastAPI(title="Car Price Valuation API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error while processing request."},
    )


@app.get("/")
def serve_frontend():
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    return {"message": "Car Price Valuation API is running. Visit /docs or /health."}


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: CarPricePredictor = request.app.state.predictor
    meta = predictor.metadata if predictor else {}
    return HealthResponse(
        status="ok" if (predictor and predictor.is_loaded) else "degraded",
        model_loaded=bool(predictor and predictor.is_loaded),
        model_name=meta.get("model_name"),
        model_version=meta.get("model_version"),
        currency_unit=str(meta.get("currency_unit", "INR")),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    predictor: CarPricePredictor = request.app.state.predictor
    if not predictor or not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Valuation model is not loaded on the server.",
        )
    try:
        return predictor.predict(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Failed to generate price prediction.",
        ) from exc

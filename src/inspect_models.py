from src.predictor import SpamPredictorService, list_available_models

if __name__ == "__main__":
    svc = SpamPredictorService()
    print("Model loaded:", svc.is_loaded)
    print("Available models:", list_available_models(svc))

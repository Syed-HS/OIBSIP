from fastapi.testclient import TestClient
from api.main import app, service
from src.predictor import preprocess_text


def test_preprocess_and_prediction():
    client = TestClient(app)
    cleaned_spam = preprocess_text("WIN a FREE prize now! Visit http://example.com")
    cleaned_ham = preprocess_text("Hey, are we still meeting for lunch at 1pm?")
    assert isinstance(cleaned_spam, str) and len(cleaned_spam) > 0
    assert isinstance(cleaned_ham, str) and len(cleaned_ham) > 0

    if service.is_loaded:
        res = client.post("/predict", json={"message": "Claim your FREE gift card today!"})
        assert res.status_code == 200
        body = res.json()
        assert body["prediction"] in {"spam", "ham"}
        assert isinstance(body["is_spam"], bool)
        assert 0.0 <= body["spam_probability"] <= 1.0
        assert 0.0 <= body["confidence_score"] <= 1.0
        assert isinstance(body["model_used"], str)


def test_health_endpoint():
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert isinstance(data["model_loaded"], bool)


def test_predict_rejects_empty_and_whitespace():
    client = TestClient(app)
    for blank_msg in ["", "   ", "\n\t  "]:
        res = client.post("/predict", json={"message": blank_msg})
        assert res.status_code in {400, 422}

def test_has_loaded_model_returns_bool():
    from api.main import service
    from src.predictor import has_loaded_model
    assert isinstance(has_loaded_model(service), bool)

def test_format_percentage():
    from src.predictor import format_percentage
    assert format_percentage(0.875) == "87.50%"

def test_normalize_whitespace():
    from src.predictor import normalize_whitespace
    assert normalize_whitespace("  hello   world \n\t ") == "hello world"

def test_list_available_models():
    from api.main import service
    from src.predictor import list_available_models
    models = list_available_models(service)
    assert isinstance(models, list)

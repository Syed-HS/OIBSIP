from fastapi.testclient import TestClient

from backend.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["model_loaded"] is True
        assert payload["currency_unit"] == "INR"


def test_predict_valid_input():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "brand": "Maruti Suzuki",
                "model": "Swift",
                "year": 2019,
                "km_driven": 42000,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "owner": "first",
            },
        )
        assert response.status_code == 200
        payload = response.json()
        assert isinstance(payload["predicted_price"], float)
        assert payload["predicted_price"] > 0
        assert payload["currency_unit"] == "INR"
        assert "model_version" in payload


def test_predict_rejects_negative_km_driven():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "brand": "Maruti Suzuki",
                "model": "Swift",
                "year": 2019,
                "km_driven": -100,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "owner": "first",
            },
        )
        assert response.status_code == 422


def test_predict_rejects_missing_required_field():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "brand": "Maruti Suzuki",
                "year": 2019,
                "km_driven": 42000,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "owner": "first",
            },
        )
        assert response.status_code == 422


def test_predict_rejects_missing_year_and_car_age():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "brand": "Maruti Suzuki",
                "model": "Swift",
                "km_driven": 42000,
                "fuel_type": "Petrol",
                "transmission": "Manual",
                "owner": "first",
            },
        )
        assert response.status_code == 422

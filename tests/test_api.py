import pytest
from fastapi.testclient import TestClient

FLIGHT = {
    "airline": "Vistara", "source_city": "Delhi", "destination_city": "Mumbai",
    "departure_time": "Morning", "arrival_time": "Afternoon", "stops": "zero",
    "class": "Economy", "duration": 2.25, "days_left": 14,
}


@pytest.fixture(scope="module")
def client(trained):
    import app as app_module

    with TestClient(app_module.app) as c:
        yield c


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()

    assert body["model_loaded"] is True and body["model_version"]


def test_predict_returns_price_and_ordered_range(client):
    body = client.post("/predict", json=FLIGHT).json()

    assert body["currency"] == "INR"
    assert body["low"] <= body["price"] <= body["high"]


def test_business_costs_more_than_economy(client):
    economy = client.post("/predict", json=FLIGHT).json()["price"]
    business = client.post("/predict", json={**FLIGHT, "class": "Business"}).json()["price"]

    assert business > 2 * economy


def test_batch(client):
    body = client.post("/predict/batch", json={"flights": [FLIGHT, {**FLIGHT, "days_left": 2}]}).json()

    assert len(body["predictions"]) == 2


@pytest.mark.parametrize("change", [
    {"airline": "PanAm"},
    {"destination_city": "Delhi"},          # same as source
    {"duration": 0},
    {"days_left": 0},
    {"class": "First"},
])
def test_invalid_input_is_a_422_not_a_500(client, change):
    assert client.post("/predict", json={**FLIGHT, **change}).status_code == 422


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"flights": []}).status_code == 422


def test_model_endpoint(client):
    body = client.get("/model").json()

    assert body["selected_model"] and "mae" in body["test_metrics"]


def test_html_form_round_trip(client):
    assert client.get("/").status_code == 200

    form = {**FLIGHT, "classs": "Economy"}
    form.pop("class")
    page = client.post("/", data=form)

    assert page.status_code == 200
    assert "₹" in page.text and "$" not in page.text


def test_html_form_shows_validation_error(client):
    form = {**FLIGHT, "classs": "Economy", "destination_city": "Delhi"}
    form.pop("class")

    page = client.post("/", data=form)

    assert page.status_code == 422 and "must differ" in page.text

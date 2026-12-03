"""
Flight fare prediction service.

    uvicorn app:app --host 0.0.0.0 --port 8080

GET  /                  HTML form (the original UI)
POST /predict           one flight  -> fare + 80% range
POST /predict/batch     up to 1000 flights
GET  /model             metadata of the loaded model
GET  /health            liveness + whether a model is loaded
GET  /docs              interactive OpenAPI docs
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from src.FlightPricePrediction.api_schema import BatchRequest, BatchResponse, FarePrediction, FlightQuery
from src.FlightPricePrediction.config import CATEGORIES
from src.FlightPricePrediction.pipeline.Prediction_pipeline import PredictPipeline

BASE_DIR = Path(__file__).resolve().parent
pipeline = PredictPipeline()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model at startup so the first request is not slow, but keep
    # serving /health if training has not been run yet.
    try:
        _ = pipeline.bundle
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="Flight Fare Prediction API",
    description="Predicts Indian domestic flight fares with an 80% prediction interval.",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def _predict(rows: list[dict]) -> list[FarePrediction]:
    try:
        result = pipeline.predict_with_range(pd.DataFrame(rows))
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    version = pipeline.metadata["version"]

    return [
        FarePrediction(price=round(r.price, 2), low=round(r.low, 2), high=round(r.high, 2), model_version=version)
        for r in result.itertuples()
    ]


@app.post("/predict", response_model=FarePrediction)
def predict(query: FlightQuery) -> FarePrediction:
    return _predict([query.as_row()])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(request: BatchRequest) -> BatchResponse:
    return BatchResponse(predictions=_predict([q.as_row() for q in request.flights]))


@app.get("/model")
def model_info() -> dict:
    try:
        meta = pipeline.metadata
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {key: meta[key] for key in ("version", "selected_model", "test_metrics", "interval", "trained_rows", "data_sha256")}


@app.get("/health")
def health() -> dict:
    try:
        version = pipeline.metadata["version"]
        return {"status": "ok", "model_loaded": True, "model_version": version}
    except FileNotFoundError:
        return {"status": "ok", "model_loaded": False, "model_version": None}


# =========================
# HTML form (original UI)
# =========================


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def form(request: Request):
    return templates.TemplateResponse(request, "form.html", {"categories": CATEGORIES})


@app.post("/", response_class=HTMLResponse, include_in_schema=False)
def form_submit(
    request: Request,
    airline: str = Form(...),
    source_city: str = Form(...),
    departure_time: str = Form(...),
    stops: str = Form(...),
    arrival_time: str = Form(...),
    destination_city: str = Form(...),
    classs: str = Form(...),
    duration: float = Form(...),
    days_left: int = Form(...),
):
    try:
        query = FlightQuery(
            airline=airline, source_city=source_city, departure_time=departure_time, stops=stops,
            arrival_time=arrival_time, destination_city=destination_city, travel_class=classs,
            duration=duration, days_left=days_left,
        )
    except ValidationError as error:
        message = "; ".join(e["msg"] for e in error.errors())
        return templates.TemplateResponse(request, "form.html", {"categories": CATEGORIES, "error": message},
                                          status_code=422)

    result = _predict([query.as_row()])[0]

    return templates.TemplateResponse(request, "result.html", {"result": result, "query": query})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8080")))

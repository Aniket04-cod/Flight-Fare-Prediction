# Serves the trained model. Train first (python -m src.FlightPricePrediction.pipeline.Training_pipeline)
# so Artifacts/model_bundle.joblib exists, then: docker build -t flight-fare . && docker run -p 8080:8080 flight-fare
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_TELEMETRY=true

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-serve.txt ./
RUN pip install -r requirements-serve.txt
COPY src ./src

COPY app.py ./
COPY templates ./templates
COPY static ./static
COPY Artifacts/model_bundle.joblib ./Artifacts/model_bundle.joblib

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]

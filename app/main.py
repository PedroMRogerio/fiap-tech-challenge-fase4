import json
import time
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
import yfinance as yf
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator

from app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


MODEL_PATH = Path("models/lstm_model.keras")
SCALER_PATH = Path("models/scaler.pkl")
METADATA_PATH = Path("models/metadata.json")


if not MODEL_PATH.exists():
    raise RuntimeError(
        "Modelo não encontrado. Execute o treinamento primeiro."
    )

if not SCALER_PATH.exists():
    raise RuntimeError(
        "Scaler não encontrado. Execute o treinamento primeiro."
    )

if not METADATA_PATH.exists():
    raise RuntimeError(
        "Metadata não encontrada. Execute o treinamento primeiro."
    )


model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8",
) as metadata_file:
    metadata = json.load(metadata_file)


app = FastAPI(
    title="Stock Price LSTM API",
    description=(
        "API para previsão do próximo preço de fechamento "
        "da ação PETR4.SA usando uma rede neural LSTM."
    ),
    version="1.0.0",
)


Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics",
)


@app.get("/")
def root() -> dict:
    return {
        "message": "API de previsão LSTM em funcionamento.",
        "documentation": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
    )


@app.get("/model-info")
def model_info() -> dict:
    return metadata


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    request: PredictionRequest,
) -> PredictionResponse:
    start_time = time.perf_counter()

    try:
        prices_array = np.array(
            request.prices,
            dtype=np.float32,
        ).reshape(-1, 1)

        scaled_prices = scaler.transform(prices_array)

        model_input = scaled_prices.reshape(
            1,
            metadata["window_size"],
            1,
        )

        prediction_scaled = model.predict(
            model_input,
            verbose=0,
        )

        prediction = scaler.inverse_transform(
            prediction_scaled
        )[0][0]

        last_price = request.prices[-1]

        predicted_change = prediction - last_price

        predicted_change_percentage = (
            predicted_change / last_price
        ) * 100

        elapsed_time = time.perf_counter() - start_time

        print(
            f"Previsão realizada em "
            f"{elapsed_time:.4f} segundos."
        )

        return PredictionResponse(
            symbol=metadata["symbol"],
            window_size=metadata["window_size"],
            predicted_close=round(float(prediction), 2),
            last_informed_close=round(float(last_price), 2),
            predicted_change=round(
                float(predicted_change),
                2,
            ),
            predicted_change_percentage=round(
                float(predicted_change_percentage),
                2,
            ),
        )
    
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erro durante a previsão: {error}",
        ) from error
        
@app.get(
    "/predict/latest",
    response_model=PredictionResponse,
)
def predict_latest() -> PredictionResponse:
    try:
        stock_data = yf.download(
            metadata["symbol"],
            period="6mo",
            auto_adjust=False,
            progress=False,
        )

        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = (
                stock_data.columns.get_level_values(0)
            )

        close_prices = (
            stock_data["Close"]
            .dropna()
            .tail(metadata["window_size"])
            .tolist()
        )

        if len(close_prices) < metadata["window_size"]:
            raise HTTPException(
                status_code=400,
                detail="Não há dados históricos suficientes.",
            )

        request = PredictionRequest(
            prices=close_prices,
        )

        return predict(request)

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao buscar os dados: {error}",
        ) from error
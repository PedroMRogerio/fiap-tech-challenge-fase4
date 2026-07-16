import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from src.preprocessing import prepare_data


DATA_PATH = Path("data/raw/petr4.csv")
MODEL_PATH = Path("models/lstm_model.keras")
METADATA_PATH = Path("models/metadata.json")
RESULTS_PATH = Path("data/processed/predictions.csv")
PLOT_PATH = Path("data/processed/predictions.png")

WINDOW_SIZE = 60
RANDOM_SEED = 42


def configure_random_seed() -> None:
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)


def build_model(window_size: int) -> Sequential:
    model = Sequential(
        [
            LSTM(
                units=64,
                return_sequences=True,
                input_shape=(window_size, 1),
            ),
            Dropout(0.20),

            LSTM(
                units=32,
                return_sequences=False,
            ),
            Dropout(0.20),

            Dense(units=16, activation="relu"),
            Dense(units=1),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mean_absolute_error"],
    )

    return model


def calculate_metrics(
    real_values: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    mae = mean_absolute_error(real_values, predictions)

    rmse = np.sqrt(
        mean_squared_error(real_values, predictions)
    )

    mape = (
        mean_absolute_percentage_error(
            real_values,
            predictions,
        )
        * 100
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
    }


def main() -> None:
    configure_random_seed()

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Arquivo de dados não encontrado. "
            "Execute primeiro: python -m src.data"
        )

    dataframe = pd.read_csv(DATA_PATH)

    prepared = prepare_data(
        dataframe=dataframe,
        window_size=WINDOW_SIZE,
    )

    X_train = prepared["X_train"]
    y_train = prepared["y_train"]

    X_validation = prepared["X_validation"]
    y_validation = prepared["y_validation"]

    X_test = prepared["X_test"]
    y_test = prepared["y_test"]

    scaler = prepared["scaler"]

    print("Formato do treino:", X_train.shape)
    print("Formato da validação:", X_validation.shape)
    print("Formato do teste:", X_test.shape)

    model = build_model(WINDOW_SIZE)

    model.summary()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1,
    )

    model = tf.keras.models.load_model(MODEL_PATH)

    predictions_scaled = model.predict(X_test)

    predictions = scaler.inverse_transform(
        predictions_scaled
    )

    real_values = scaler.inverse_transform(
        y_test.reshape(-1, 1)
    )

    metrics = calculate_metrics(
        real_values=real_values,
        predictions=predictions,
    )

    print("\nMétricas do teste")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")

    metadata = {
        "symbol": "PETR4.SA",
        "target_column": "Close",
        "window_size": WINDOW_SIZE,
        "train_percentage": 0.70,
        "validation_percentage": 0.15,
        "test_percentage": 0.15,
        "metrics": metrics,
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            ensure_ascii=False,
            indent=4,
        )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = pd.DataFrame(
        {
            "real": real_values.flatten(),
            "prediction": predictions.flatten(),
        }
    )

    results.to_csv(RESULTS_PATH, index=False)

    plt.figure(figsize=(14, 6))
    plt.plot(
        results["real"],
        label="Valor real",
    )
    plt.plot(
        results["prediction"],
        label="Previsão",
    )
    plt.title("Valor real versus previsão da LSTM")
    plt.xlabel("Observação")
    plt.ylabel("Preço de fechamento")
    plt.legend()
    plt.grid()
    plt.savefig(PLOT_PATH, bbox_inches="tight")
    plt.show()

    plt.figure(figsize=(12, 5))
    plt.plot(history.history["loss"], label="Treino")
    plt.plot(
        history.history["val_loss"],
        label="Validação",
    )
    plt.title("Evolução da função de perda")
    plt.xlabel("Época")
    plt.ylabel("Erro")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
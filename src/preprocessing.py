from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


SCALER_PATH = Path("models/scaler.pkl")


def create_sequences(
    values: np.ndarray,
    window_size: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transforma uma série em sequências.

    Exemplo:
    Entrada: dias 1 até 60
    Saída esperada: dia 61
    """

    X = []
    y = []

    for index in range(window_size, len(values)):
        X.append(values[index - window_size:index])
        y.append(values[index])

    return np.array(X), np.array(y)


def prepare_data(
    dataframe: pd.DataFrame,
    window_size: int = 60,
):
    """
    Separa os dados cronologicamente, ajusta o scaler somente
    no treino e cria sequências para treino, validação e teste.
    """

    df = dataframe.copy()

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    df = df.dropna(subset=["Close"])

    close_values = df[["Close"]].values

    total_size = len(close_values)

    train_end = int(total_size * 0.70)
    validation_end = int(total_size * 0.85)

    train_values = close_values[:train_end]
    validation_values = close_values[
        train_end - window_size:validation_end
    ]
    test_values = close_values[
        validation_end - window_size:
    ]

    scaler = MinMaxScaler(feature_range=(0, 1))

    # O scaler aprende apenas com os dados de treino.
    train_scaled = scaler.fit_transform(train_values)

    validation_scaled = scaler.transform(validation_values)
    test_scaled = scaler.transform(test_values)

    X_train, y_train = create_sequences(
        train_scaled,
        window_size,
    )

    X_validation, y_validation = create_sequences(
        validation_scaled,
        window_size,
    )

    X_test, y_test = create_sequences(
        test_scaled,
        window_size,
    )

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_validation": X_validation,
        "y_validation": y_validation,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "train_end": train_end,
        "validation_end": validation_end,
        "dates": df["Date"].values,
    }
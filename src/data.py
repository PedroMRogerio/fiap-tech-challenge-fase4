from pathlib import Path

import pandas as pd
import yfinance as yf


RAW_DATA_PATH = Path("data/raw/petr4.csv")


def download_stock_data(
    symbol: str = "PETR4.SA",
    start_date: str = "2015-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    
    #Baixa os dados históricos de uma ação usando o Yahoo Finance.
    
    data = yf.download(
        symbol,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
    )

    if data.empty:
        raise ValueError(
            f"Nenhum dado foi encontrado para o ativo {symbol}."
        )

    # Algumas versões do yfinance retornam colunas em MultiIndex.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = {
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Colunas ausentes no dataset: {missing_columns}"
        )

    data = data.reset_index()

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(RAW_DATA_PATH, index=False)

    return data


if __name__ == "__main__":
    dataframe = download_stock_data()

    print(dataframe.head())
    print()
    print(dataframe.info())
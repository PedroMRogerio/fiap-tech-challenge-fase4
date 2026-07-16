from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    prices: list[float] = Field(
        ...,
        description=(
            "Lista contendo exatamente os últimos "
            "60 preços de fechamento."
        ),
        examples=[
            [
                32.10,
                32.30,
                32.45,
                32.20,
            ]
        ],
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(
        cls,
        prices: list[float],
    ) -> list[float]:
        if len(prices) != 60:
            raise ValueError(
                "É necessário fornecer exatamente 60 preços."
            )

        if any(price <= 0 for price in prices):
            raise ValueError(
                "Todos os preços devem ser maiores que zero."
            )

        return prices


class PredictionResponse(BaseModel):
    symbol: str
    window_size: int
    predicted_close: float
    last_informed_close: float
    predicted_change: float
    predicted_change_percentage: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
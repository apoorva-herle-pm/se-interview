"""Currency conversion tool.

Rates come from the open-access endpoint of ExchangeRate-API
(https://www.exchangerate-api.com). It needs no key and covers about 160
currencies. Its terms ask for attribution and for clients to cache: rates
change once a day, so a single request for USD-based rates is kept until the
provider's next update, and every currency pair is derived from it.
"""

import time
from datetime import datetime, timezone
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

RATES_URL = "https://open.er-api.com/v6/latest/USD"
ATTRIBUTION = "Rates By Exchange Rate API (https://www.exchangerate-api.com)"
REQUEST_TIMEOUT_SECONDS = 10.0
MIN_CACHE_SECONDS = 3600


class Money(BaseModel):
    amount: float = Field(ge=0, description="The amount as a plain number, for example 180 or 372.5.")
    currency: str = Field(description="Three-letter code of the currency the amount is in, for example 'EUR'.")
    label: str | None = Field(
        default=None,
        description="What the amount is for, for example 'Hotel, 4 nights'. Give one when converting several costs.",
    )


class CurrencyConversionInput(BaseModel):
    amounts: list[Money] = Field(
        min_length=1,
        max_length=20,
        description="One or more amounts to convert. Pass every cost of a trip budget in one call to get a total.",
    )
    to_currency: str = Field(description="Three-letter code of the currency to convert into, for example 'INR'.")


class Conversion(BaseModel):
    label: str | None = None
    amount: float
    currency: str
    rate: float = Field(description="Units of the target currency per one unit of this currency.")
    converted: float


class CurrencyConversionResult(BaseModel):
    status: Literal["ok", "error"]
    to_currency: str
    conversions: list[Conversion] = Field(default_factory=list)
    total: float | None = Field(default=None, description="Sum of the converted amounts, in the target currency.")
    rates_date: str | None = Field(default=None, description="Day the rates were published, YYYY-MM-DD (UTC).")
    message: str | None = Field(default=None, description="What went wrong, when status is 'error'.")
    source: str = ATTRIBUTION


class RatesUnavailable(Exception):
    """The exchange-rate provider could not be reached or returned an error."""


_cache: dict = {}


def usd_rates() -> tuple[dict[str, float], str]:
    """Return (rates per 1 USD, publication date), fetching only when the cached copy has expired."""
    now = time.time()
    if _cache and now < _cache["expires"]:
        return _cache["rates"], _cache["date"]
    try:
        response = httpx.get(RATES_URL, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RatesUnavailable(f"The exchange-rate provider could not be reached ({type(exc).__name__}).") from exc
    if data.get("result") != "success" or not data.get("rates"):
        raise RatesUnavailable(f"The exchange-rate provider returned an error ({data.get('error-type', 'unknown')}).")

    published = datetime.fromtimestamp(data.get("time_last_update_unix", now), tz=timezone.utc).date().isoformat()
    _cache.update(
        rates=data["rates"],
        date=published,
        expires=max(now + MIN_CACHE_SECONDS, data.get("time_next_update_unix", 0)),
    )
    return _cache["rates"], _cache["date"]


def convert(amounts: list[Money], to_currency: str) -> CurrencyConversionResult:
    """Convert each amount into `to_currency` and add them up. Failures come back as a result, not an exception."""
    target = to_currency.strip().upper()
    try:
        rates, published = usd_rates()
    except RatesUnavailable as exc:
        return CurrencyConversionResult(status="error", to_currency=target, message=str(exc))

    codes = [money.currency.strip().upper() for money in amounts]
    unknown = sorted({code for code in [target, *codes] if code not in rates})
    if unknown:
        return CurrencyConversionResult(
            status="error",
            to_currency=target,
            message=f"Unknown currency code: {', '.join(unknown)}. Use ISO 4217 codes such as USD, EUR or JPY.",
        )

    conversions = []
    for money, code in zip(amounts, codes):
        rate = rates[target] / rates[code]
        conversions.append(
            Conversion(
                label=money.label,
                amount=money.amount,
                currency=code,
                rate=float(f"{rate:.6g}"),
                converted=round(money.amount * rate, 2),
            )
        )
    return CurrencyConversionResult(
        status="ok",
        to_currency=target,
        conversions=conversions,
        total=round(sum(conversion.converted for conversion in conversions), 2),
        rates_date=published,
    )


@tool("convert_currency", args_schema=CurrencyConversionInput)
def convert_currency(amounts: list[Money], to_currency: str) -> dict:
    """Convert one or more amounts of money into another currency at today's reference rate.

    Use it whenever an answer involves an amount in a different currency, and
    to total a trip budget: pass every cost in one call, each with a label,
    and read `total`. Rates are daily reference rates, so a bank or card will
    charge slightly more.
    """
    return convert(amounts, to_currency).model_dump(mode="json", exclude_none=True)

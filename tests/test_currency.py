import httpx
import pytest

from tools import currency
from tools.currency import Money, convert, convert_currency

RATES = {"USD": 1.0, "EUR": 0.8, "JPY": 160.0, "INR": 90.0}


@pytest.fixture
def provider(monkeypatch):
    """Replace the HTTP call; returns the list of URLs requested."""
    requested = []

    def install(body=None, raises=None):
        def fake_get(url, **kwargs):
            requested.append(url)
            if raises:
                raise raises
            return httpx.Response(200, json=body, request=httpx.Request("GET", url))

        monkeypatch.setattr(httpx, "get", fake_get)
        return requested

    return install


def success(rates=RATES):
    return {
        "result": "success",
        "time_last_update_unix": 1796515351,  # 2026-12-06 UTC
        "time_next_update_unix": 1796603741,
        "rates": rates,
    }


def test_converts_through_usd_and_totals(provider):
    provider(success())

    result = convert(
        [Money(amount=100, currency="USD", label="Flight"), Money(amount=200, currency="EUR", label="Hotel")], "INR"
    )

    assert result.status == "ok"
    assert result.to_currency == "INR"
    assert [c.converted for c in result.conversions] == [9000.0, 22500.0]  # 200 EUR = 250 USD = 22,500 INR
    assert result.conversions[1].rate == 112.5
    assert result.total == 31500.0
    assert result.rates_date == "2026-12-06"
    assert "exchangerate-api.com" in result.source


def test_codes_are_case_insensitive(provider):
    provider(success())

    result = convert([Money(amount=1600, currency="jpy")], " usd ")

    assert result.conversions[0].converted == 10.0
    assert result.conversions[0].currency == "JPY"


def test_unknown_code_is_reported_by_name(provider):
    provider(success())

    result = convert([Money(amount=1, currency="XXQ")], "USD")

    assert result.status == "error"
    assert "XXQ" in result.message
    assert result.conversions == []


def test_provider_failure_becomes_an_error_result(provider):
    provider(raises=httpx.ConnectError("no network"))

    result = convert([Money(amount=1, currency="USD")], "EUR")

    assert result.status == "error"
    assert "could not be reached" in result.message


def test_provider_error_payload_becomes_an_error_result(provider):
    provider({"result": "error", "error-type": "unsupported-code"})

    assert convert([Money(amount=1, currency="USD")], "EUR").status == "error"


def test_rates_are_fetched_once_and_reused(provider):
    requested = provider(success())

    convert([Money(amount=1, currency="USD")], "EUR")
    convert([Money(amount=5, currency="JPY")], "INR")

    assert requested == [currency.RATES_URL]


def test_the_tool_accepts_model_arguments_and_returns_plain_json_data(provider):
    provider(success())

    output = convert_currency.invoke({"amounts": [{"amount": 50, "currency": "EUR"}], "to_currency": "USD"})

    assert output["status"] == "ok"
    assert output["total"] == 62.5
    assert "label" not in output["conversions"][0]

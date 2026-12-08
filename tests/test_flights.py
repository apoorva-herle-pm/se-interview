from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from helpers import load_fixture
from tools import flights
from tools.flights import FlightSearchError, find_flights, search_flights

TODAY = date(2026, 12, 6)


@pytest.fixture
def kiwi(monkeypatch):
    """Replace the network call; returns the list of argument dicts it was called with."""
    calls = []

    def install(payload=None, error=None):
        def fake(arguments):
            calls.append(arguments)
            if error:
                raise FlightSearchError(error)
            return payload

        monkeypatch.setattr(flights, "call_kiwi_search", fake)
        return calls

    return install


def test_one_way_results_are_trimmed_and_cheapest_first(kiwi):
    kiwi(load_fixture("kiwi_oneway_sfo_nrt.json"))

    result = find_flights("SFO", "NRT", date(2027, 2, 17), max_results=2, today=TODAY)

    assert result.status == "ok"
    assert result.total_found == 4
    assert [option.price for option in result.options] == sorted(option.price for option in result.options)
    assert len(result.options) == 2
    cheapest = result.options[0]
    assert cheapest.currency == "USD"
    assert cheapest.trip_type == "oneway"
    assert cheapest.inbound is None
    assert cheapest.outbound.route == ["SFO", "NRT"]
    assert cheapest.outbound.stops == 0
    assert cheapest.outbound.duration_minutes == 670
    assert cheapest.outbound.airlines == ["ZIPAIR"]
    assert cheapest.booking_url.startswith("https://")


def test_the_result_says_how_many_travellers_the_prices_cover(kiwi):
    calls = kiwi(load_fixture("kiwi_oneway_sfo_nrt.json"))

    result = find_flights("SFO", "NRT", date(2027, 2, 17), adults=2, today=TODAY)

    assert calls[0]["adults"] == 2
    assert result.adults == 2


def test_a_search_that_fails_still_reports_the_travellers_asked_for(kiwi):
    # Found in a Phoenix trace: a rejected search for two adults came back with "adults": 1.
    kiwi(error="The flight provider took too long to answer.")

    rejected = find_flights("SFO", "NRT", date(2027, 2, 17), return_from=date(2027, 2, 20), stay_nights=3, adults=2, today=TODAY)
    failed = find_flights("SFO", "NRT", date(2027, 2, 17), adults=2, today=TODAY)

    assert (rejected.status, rejected.adults) == ("error", 2)
    assert (failed.status, failed.adults) == ("error", 2)


def test_return_trip_has_an_inbound_leg(kiwi):
    kiwi(load_fixture("kiwi_return_lon_bcn.json"))

    result = find_flights(
        "London", "Barcelona", date(2027, 3, 12), return_from=date(2027, 3, 19), currency="EUR", today=TODAY
    )

    option = result.options[0]
    assert option.trip_type == "return"
    assert option.currency == "EUR"
    assert option.outbound.route[-1] == "BCN"
    assert option.inbound.route[0] == "BCN"


def test_dates_are_sent_in_the_providers_format(kiwi):
    calls = kiwi(load_fixture("kiwi_return_lon_bcn.json"))

    find_flights(
        "London",
        "Barcelona",
        depart_from=date(2027, 3, 12),
        depart_to=date(2027, 3, 14),
        return_from=date(2027, 3, 19),
        return_to=date(2027, 3, 21),
        currency="eur",
        nonstop_only=True,
        today=TODAY,
    )

    assert calls == [
        {
            "flyFrom": "London",
            "flyTo": "Barcelona",
            "departureDate": "12/03/2027",
            "departureDateTo": "14/03/2027",
            "returnDate": "19/03/2027",
            "returnDateTo": "21/03/2027",
            "adults": 1,
            "currency": "EUR",
            "sort": "price",
            "max_sector_stopovers": 0,
        }
    ]


def test_a_fixed_stay_is_sent_as_a_minimum_and_maximum_number_of_nights(kiwi):
    calls = kiwi(load_fixture("kiwi_return_lon_bcn.json"))

    find_flights("London", "Madrid", date(2027, 5, 1), depart_to=date(2027, 5, 5), stay_nights=5, today=TODAY)

    assert calls[0]["nights_in_dst_from"] == calls[0]["nights_in_dst_to"] == 5
    assert "returnDate" not in calls[0]


def test_a_window_that_has_already_begun_starts_today(kiwi):
    calls = kiwi(load_fixture("kiwi_return_lon_bcn.json"))

    result = find_flights(
        "London", "Barcelona", date(2026, 12, 1), depart_to=date(2026, 12, 31), stay_nights=3, today=TODAY
    )

    assert result.status == "ok"
    assert calls[0]["departureDate"] == "06/12/2026"
    assert calls[0]["departureDateTo"] == "31/12/2026"


@pytest.mark.parametrize(
    "dates, expected",
    [
        ({"depart_from": date(2025, 2, 17)}, "in the past"),
        ({"depart_from": date(2026, 11, 1), "depart_to": date(2026, 11, 30)}, "in the past"),
        ({"depart_from": date(2027, 2, 17), "depart_to": date(2027, 2, 10)}, "depart_to is before"),
        ({"depart_from": date(2027, 2, 17), "return_from": date(2027, 2, 1)}, "return_from is before"),
        ({"depart_from": date(2027, 2, 17), "return_to": date(2027, 2, 20)}, "without return_from"),
        ({"depart_from": date(2027, 2, 17), "return_from": date(2027, 2, 20), "stay_nights": 3}, "not both"),
    ],
)
def test_impossible_dates_are_rejected_without_calling_the_provider(kiwi, dates, expected):
    calls = kiwi(load_fixture("kiwi_oneway_sfo_nrt.json"))

    result = find_flights("SFO", "NRT", today=TODAY, **dates)

    assert result.status == "error"
    assert expected in result.message
    assert calls == []


def test_provider_failure_becomes_an_error_result(kiwi):
    kiwi(error="The flight provider took too long to answer.")

    result = find_flights("SFO", "NRT", date(2027, 2, 17), today=TODAY)

    assert result.status == "error"
    assert result.options == []
    assert "too long" in result.message


def test_no_itineraries_is_reported_as_no_results(kiwi):
    kiwi({"itineraries": [], "currency": "USD", "error": None})

    result = find_flights("Xyzzyville", "Tokyo", date(2027, 2, 17), adults=3, today=TODAY)

    assert result.status == "no_results"
    assert result.adults == 3
    assert "No flights were found" in result.message


def test_today_is_never_behind_the_utc_date():
    # The provider rejects a day that is over in UTC, even if it is still that day locally.
    assert flights._today() >= datetime.now(timezone.utc).date()
    assert flights._today() >= date.today()


def test_the_tool_returns_plain_json_data(kiwi):
    kiwi(load_fixture("kiwi_oneway_sfo_nrt.json"))
    next_month = date.today() + timedelta(days=30)

    output = search_flights.invoke(
        {"origin": "SFO", "destination": "NRT", "depart_from": next_month.isoformat(), "max_results": 1}
    )

    assert output["status"] == "ok"
    assert set(output["options"][0]) == {"price", "currency", "trip_type", "outbound", "booking_url"}


# The provider replies with JSON-RPC inside a one-event SSE stream.


def sse(message: str) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f"event: message\ndata: {message}\n\n",
        request=httpx.Request("POST", flights.KIWI_MCP_URL),
    )


def test_reads_the_structured_result_from_an_sse_reply(monkeypatch):
    reply = '{"jsonrpc":"2.0","id":1,"result":{"isError":false,"structuredContent":{"itineraries":[],"error":null}}}'
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: sse(reply))

    assert flights.call_kiwi_search({}) == {"itineraries": [], "error": None}


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"jsonrpc":"2.0","id":1,"result":{"isError":true,"content":[{"type":"text","text":"Field required"}]}}', "Field required"),
        ('{"jsonrpc":"2.0","id":1,"result":{"structuredContent":{"error":"Currency \'ZZZ\' is not supported."}}}', "not supported"),
        ('{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"Unknown tool"}}', "Unknown tool"),
    ],
)
def test_provider_errors_raise_with_the_providers_message(monkeypatch, reply, expected):
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: sse(reply))

    with pytest.raises(FlightSearchError, match=expected):
        flights.call_kiwi_search({})


def test_a_timeout_raises_a_readable_error(monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "post", timeout)

    with pytest.raises(FlightSearchError, match="too long"):
        flights.call_kiwi_search({})

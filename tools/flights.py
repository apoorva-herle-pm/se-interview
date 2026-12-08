"""Flight search tool.

Fares come from Kiwi.com's public MCP server (https://mcp.kiwi.com), which
needs no API key. That server's own `search-flight` tool takes about fifty
parameters and returns around 14 KB per search, so the agent is not given it
directly. It gets this wrapper instead: a short argument list with ISO dates,
and a compact typed result holding only the cheapest few options.
"""

import json
from datetime import date, datetime, timezone
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

KIWI_MCP_URL = "https://mcp.kiwi.com"
REQUEST_TIMEOUT_SECONDS = 25.0


class FlightSearchInput(BaseModel):
    origin: str = Field(
        description="Where the trip starts: a city, an airport name or an IATA code, for example 'San Francisco' or 'SFO'."
    )
    destination: str = Field(description="Where the trip goes, in the same form as origin.")
    depart_from: date = Field(description="Earliest departure date, as YYYY-MM-DD.")
    depart_to: date | None = Field(
        default=None,
        description="Latest departure date, as YYYY-MM-DD, when the traveller is flexible. Leave out to search a single day.",
    )
    return_from: date | None = Field(
        default=None,
        description="Earliest return date, as YYYY-MM-DD. Leave out for a one-way trip, or when using stay_nights.",
    )
    return_to: date | None = Field(
        default=None, description="Latest return date, as YYYY-MM-DD, when the return is flexible."
    )
    stay_nights: int | None = Field(
        default=None,
        ge=1,
        le=60,
        description=(
            "For a round trip of a set length: the number of nights at the destination. Use it instead of return "
            "dates when the traveller says how long the trip is, for example 'a week in early May'."
        ),
    )
    adults: int = Field(default=1, ge=1, le=9, description="Number of adult travellers.")
    currency: str = Field(
        default="USD", description="Three-letter code of the currency to price in, for example 'USD' or 'EUR'."
    )
    nonstop_only: bool = Field(default=False, description="Set to true only when the traveller asks for direct flights.")
    max_results: int = Field(default=5, ge=1, le=10, description="How many of the cheapest options to return.")


class FlightLeg(BaseModel):
    """One direction of travel. It can consist of several connecting flights."""

    route: list[str] = Field(description="Airport codes in order, including layovers.")
    from_city: str
    to_city: str
    departure: str = Field(description="Local departure time, ISO 8601.")
    arrival: str = Field(description="Local arrival time, ISO 8601.")
    duration_minutes: int
    stops: int
    airlines: list[str]
    flight_numbers: list[str]


class FlightOption(BaseModel):
    price: float = Field(description="Total for all travellers, not per person.")
    currency: str
    trip_type: Literal["oneway", "return"]
    outbound: FlightLeg
    inbound: FlightLeg | None = None
    booking_url: str


class FlightSearchResult(BaseModel):
    status: Literal["ok", "no_results", "error"]
    options: list[FlightOption] = Field(default_factory=list, description="Cheapest first.")
    total_found: int = Field(default=0, description="How many options the search returned before trimming.")
    adults: int = Field(default=1, description="Number of travellers the prices cover.")
    message: str | None = Field(default=None, description="Why there are no options, when status is not 'ok'.")
    source: str = "Kiwi.com"


class FlightSearchError(Exception):
    """The flight provider could not answer, or rejected the search."""


def _rpc_message(response: httpx.Response) -> dict:
    """Read the JSON-RPC reply, which the server sends either as JSON or as a one-event SSE stream."""
    if "text/event-stream" in response.headers.get("content-type", ""):
        events = [line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")]
        if not events:
            raise FlightSearchError("The flight provider sent an empty reply.")
        return json.loads(events[-1])
    return response.json()


def call_kiwi_search(arguments: dict) -> dict:
    """Call the `search-flight` tool on Kiwi's MCP server and return its structured result."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "search-flight", "arguments": arguments},
    }
    try:
        response = httpx.post(
            KIWI_MCP_URL,
            json=request,
            headers={"Accept": "application/json, text/event-stream"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        message = _rpc_message(response)
    except httpx.TimeoutException as exc:
        raise FlightSearchError("The flight provider took too long to answer.") from exc
    except (httpx.HTTPError, ValueError) as exc:
        raise FlightSearchError(f"The flight provider could not be reached ({type(exc).__name__}).") from exc

    if "error" in message:
        raise FlightSearchError(str(message["error"].get("message", "The flight provider returned an error.")))
    result = message.get("result", {})
    if result.get("isError") or "structuredContent" not in result:
        text = " ".join(part.get("text", "") for part in result.get("content", []))
        raise FlightSearchError(text or "The flight provider returned an error.")
    payload = result["structuredContent"]
    if payload.get("error"):
        raise FlightSearchError(str(payload["error"]))
    return payload


def _leg(raw: dict) -> FlightLeg:
    segments = raw["segments"]
    return FlightLeg(
        route=raw["route"],
        from_city=segments[0]["fromCity"],
        to_city=segments[-1]["toCity"],
        departure=raw["departureTime"],
        arrival=raw["arrivalTime"],
        duration_minutes=round(raw["durationSeconds"] / 60),
        stops=raw["stops"],
        airlines=list(dict.fromkeys(segment["carrierName"] for segment in segments)),
        flight_numbers=[segment["flightNumber"] for segment in segments],
    )


def _option(raw: dict, currency: str) -> FlightOption:
    return FlightOption(
        price=raw["price"],
        currency=currency,
        trip_type=raw["tripType"],
        outbound=_leg(raw["outbound"]),
        inbound=_leg(raw["inbound"]) if raw.get("inbound") else None,
        booking_url=raw["bookingUrl"],
    )


def _date_problem(
    depart_from: date,
    depart_to: date | None,
    return_from: date | None,
    return_to: date | None,
    stay_nights: int | None,
    today: date,
) -> str | None:
    if depart_from < today:
        return (
            f"depart_from {depart_from} is in the past. Today is {today}. "
            "A date given without a year means its next occurrence, so search again with a future date."
        )
    if depart_to and depart_to < depart_from:
        return "depart_to is before depart_from."
    if stay_nights and (return_from or return_to):
        return "Give either return dates or stay_nights, not both."
    if return_to and not return_from:
        return "return_to was given without return_from."
    if return_from and return_from < depart_from:
        return "return_from is before depart_from."
    if return_from and return_to and return_to < return_from:
        return "return_to is before return_from."
    return None


def _today() -> date:
    """The earliest day a search can start.

    The provider's day can be ahead of the local one: on a US west coast
    evening it already rejects the local date as past. Use whichever of the
    local and the UTC date is later.
    """
    return max(date.today(), datetime.now(timezone.utc).date())


def _kiwi_date(day: date) -> str:
    return day.strftime("%d/%m/%Y")


def find_flights(
    origin: str,
    destination: str,
    depart_from: date,
    depart_to: date | None = None,
    return_from: date | None = None,
    return_to: date | None = None,
    stay_nights: int | None = None,
    adults: int = 1,
    currency: str = "USD",
    nonstop_only: bool = False,
    max_results: int = 5,
    today: date | None = None,
) -> FlightSearchResult:
    """Search fares and return the cheapest options. Failures come back as a result, not an exception."""
    today = today or _today()
    if depart_from < today and depart_to and depart_to >= today:
        # A window that has already begun ("any time this month") starts today.
        depart_from = today
    problem = _date_problem(depart_from, depart_to, return_from, return_to, stay_nights, today)
    if problem:
        return FlightSearchResult(status="error", adults=adults, message=problem)

    arguments: dict = {
        "flyFrom": origin,
        "flyTo": destination,
        "departureDate": _kiwi_date(depart_from),
        "adults": adults,
        "currency": currency.strip().upper(),
        "sort": "price",
    }
    if depart_to and depart_to != depart_from:
        arguments["departureDateTo"] = _kiwi_date(depart_to)
    if return_from:
        arguments["returnDate"] = _kiwi_date(return_from)
        if return_to and return_to != return_from:
            arguments["returnDateTo"] = _kiwi_date(return_to)
    if stay_nights:
        # A fixed stay keeps flexible dates from pairing the latest departure with the earliest return.
        arguments["nights_in_dst_from"] = arguments["nights_in_dst_to"] = stay_nights
    if nonstop_only:
        arguments["max_sector_stopovers"] = 0

    try:
        payload = call_kiwi_search(arguments)
    except FlightSearchError as exc:
        return FlightSearchResult(status="error", adults=adults, message=str(exc))

    priced_in = payload.get("currency") or arguments["currency"]
    options = sorted(
        (_option(raw, priced_in) for raw in payload.get("itineraries") or []), key=lambda option: option.price
    )
    if not options:
        return FlightSearchResult(
            status="no_results",
            adults=adults,
            message="No flights were found. Check the place names, or try other dates or a wider date range.",
        )
    return FlightSearchResult(status="ok", options=options[:max_results], total_found=len(options), adults=adults)


@tool("search_flights", args_schema=FlightSearchInput)
def search_flights(
    origin: str,
    destination: str,
    depart_from: date,
    depart_to: date | None = None,
    return_from: date | None = None,
    return_to: date | None = None,
    stay_nights: int | None = None,
    adults: int = 1,
    currency: str = "USD",
    nonstop_only: bool = False,
    max_results: int = 5,
) -> dict:
    """Search live fares for flights between two places and return the cheapest options.

    Use it for any question about flight prices or which flights are available.
    It needs an origin, a destination and a departure date or date range. For a
    round trip add either return dates or stay_nights. Each price is the total
    for all travellers. Check the result's status: 'ok' comes with options
    sorted cheapest first, 'no_results' and 'error' come with a message.
    """
    result = find_flights(
        origin,
        destination,
        depart_from,
        depart_to,
        return_from,
        return_to,
        stay_nights,
        adults,
        currency,
        nonstop_only,
        max_results,
    )
    return result.model_dump(mode="json", exclude_none=True)

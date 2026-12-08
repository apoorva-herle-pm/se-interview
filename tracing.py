"""Sends traces of the agent to Arize Phoenix.

Calling setup_tracing() once at startup is all the setup there is.
phoenix.otel.register() builds the OpenTelemetry pipeline (tracer provider,
span processor, OTLP exporter) and, with auto_instrument=True, switches on the
OpenInference LangChain instrumentor. From then on every graph node, model
call and tool call is recorded as a span and sent to Phoenix. api.py adds one
span of its own around each request.

Settings, all optional, read from the environment or .env:
  PHOENIX_TRACING             "off" runs the app without tracing (the tests do this). Default: on.
  PHOENIX_PROJECT_NAME        the Phoenix project the traces go to. Default: travel-assistant
  PHOENIX_COLLECTOR_ENDPOINT  the address of Phoenix. Default: http://localhost:6006.
                              Given an address without a path, phoenix.otel sends spans
                              over gRPC to port 4317 on that host, not to the port in it.
"""

import os

DEFAULT_PROJECT = "travel-assistant"


def tracing_enabled() -> bool:
    return os.getenv("PHOENIX_TRACING", "on").strip().lower() not in {"off", "0", "false", "no"}


def setup_tracing():
    """Start sending traces to Phoenix. Returns the tracer provider, or None when tracing is off."""
    if not tracing_enabled():
        return None
    from phoenix.otel import register

    return register(
        project_name=os.getenv("PHOENIX_PROJECT_NAME", DEFAULT_PROJECT),
        auto_instrument=True,
        # Export in a background thread. The default in arize-phoenix-otel 0.17
        # sends each span as it ends and retries inside the request: with
        # Phoenix stopped, one /chat request took about 105 seconds. With
        # batching it took 5 ms; the spans of that request are dropped.
        batch=True,
        verbose=False,
    )

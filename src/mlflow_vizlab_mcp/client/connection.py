"""Utilities for configuring and normalizing MLflow tracking URIs.

This module keeps all tracking URI parsing rules in one place so the rest of
the codebase does not need to guess how to interpret user-provided values.

The normalization logic is intentionally permissive for common local
development inputs. For example, all of the following can be accepted:

- ``"http://127.0.0.1:5000"``
- ``"localhost:5000"``
- ``"5000"``
- ``host="mlflow.internal", port=5000``

The output is always a normalized ``http`` or ``https`` URI that can be passed
to the MLflow client.
"""

from urllib.parse import urlparse


class InvalidTrackingUri(ValueError):
    """Raised when a tracking URI cannot be normalized into a valid form."""

    pass


def normalize_tracking_uri(
    tracking_uri: str | None = None,
    *,
    host: str | None = None,
    port: int | None = None,
    scheme: str = "http",
) -> str:
    """Normalize a tracking URI into a canonical MLflow endpoint string.

    This helper accepts either a full URI or partial connection information and
    turns it into a predictable ``http`` or ``https`` URL.

    Supported examples:
    - ``tracking_uri="http://127.0.0.1:5000"``
    - ``tracking_uri="localhost:5000"``
    - ``tracking_uri="5000"``
    - ``host="127.0.0.1", port=5000``

    If only a port is provided, the function assumes a local endpoint and uses
    ``127.0.0.1`` as the default host.

    Args:
        tracking_uri:
            Raw URI string or simplified user input.
        host:
            Optional hostname used when the URI is built from parts.
        port:
            Optional port used when the URI is built from parts.
        scheme:
            URI scheme to use when the input does not already define one.

    Returns:
        A normalized tracking URI such as ``"http://127.0.0.1:5000"``.

    Raises:
        InvalidTrackingUri:
            If the input cannot be converted into a valid ``http`` or
            ``https`` tracking URI.
    """
    raw_tracking_uri = (tracking_uri or "").strip()
    raw_host = (host or "").strip()
    normalized_scheme = scheme.strip().lower() or "http"

    if raw_tracking_uri:
        # Treat a bare numeric value as a local port shorthand.
        if raw_tracking_uri.isdigit():
            port = int(raw_tracking_uri)
            raw_tracking_uri = ""
        # If the caller omitted the scheme, default to the requested one.
        elif "://" not in raw_tracking_uri:
            raw_tracking_uri = f"{normalized_scheme}://{raw_tracking_uri}"

    if not raw_tracking_uri:
        resolved_host = raw_host or "127.0.0.1"
        if port is None:
            raise InvalidTrackingUri(
                "tracking_uri is missing. Provide a full URI or at least a port."
            )
        raw_tracking_uri = f"{normalized_scheme}://{resolved_host}:{port}"

    parsed = urlparse(raw_tracking_uri)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidTrackingUri("tracking_uri must use http or https.")
    if not parsed.hostname:
        raise InvalidTrackingUri("tracking_uri must include a hostname.")

    # Rebuild the URI from parsed components so the final representation is stable.
    normalized_port = parsed.port
    if normalized_port is None and port is not None:
        normalized_port = port

    if normalized_port is None:
        return f"{parsed.scheme}://{parsed.hostname}"
    return f"{parsed.scheme}://{parsed.hostname}:{normalized_port}"

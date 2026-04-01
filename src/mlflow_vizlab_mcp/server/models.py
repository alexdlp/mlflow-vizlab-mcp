from typing import Any, Literal

from pydantic import BaseModel

from mlflow_vizlab_mcp.client.client import ExperimentView


class ErrorResponse(BaseModel):
    """Structured error payload returned by MCP tools.

    This model is the canonical shape for recoverable and non-recoverable
    errors exposed by the server tools. The MCP itself does not generate
    natural-language assistant replies; instead, it returns a predictable
    machine-readable payload that the calling LLM or client can interpret.

    Use this model when a tool cannot complete successfully but still wants to
    explain:
    - what failed
    - whether the caller can recover from it
    - which contextual values are relevant for the next step

    Typical examples in this project are:
    - the tracking URI has not been configured yet
    - the provided tracking URI is invalid
    - MLflow returned an exception while listing experiments
    - a specific run lookup failed

    Attributes:
        status:
            Constant discriminator for error payloads. Always ``"error"``.
        error_code:
            Stable programmatic identifier for the error condition, such as
            ``"missing_tracking_uri"`` or ``"mlflow_request_failed"``.
        message:
            Short human-readable explanation of the failure.
        hint:
            Optional next-step guidance for the caller. This is especially
            useful for LLM clients because it tells them what action they
            should try next.
        details:
            Optional low-level technical detail, for example the original
            exception message returned by MLflow.
        tracking_uri:
            Optional tracking URI related to the failing request.
        run_id:
            Optional run identifier related to the failing request.

    Example:
        Missing tracking URI before calling ``list_experiments``:

        ```python
        ErrorResponse(
            error_code="missing_tracking_uri",
            message="MLflow tracking URI is not configured.",
            hint="Pass a valid MLflow tracking URI to set_tracking_uri.",
        ).model_dump()
        ```

        Result:

        ```python
        {
            "status": "error",
            "error_code": "missing_tracking_uri",
            "message": "MLflow tracking URI is not configured.",
            "hint": "Pass a valid MLflow tracking URI to set_tracking_uri.",
            "details": None,
            "tracking_uri": None,
            "run_id": None,
        }
        ```

    Why it exists:
        Without a dedicated response model, each tool would build ad-hoc error
        dictionaries and the contract would drift over time. This model keeps
        the payload shape explicit and stable across the server.
    """
    status: Literal["error"] = "error"
    error_code: str
    message: str
    hint: str | None = None
    details: str | None = None
    tracking_uri: str | None = None
    run_id: str | None = None



from functools import cached_property
from operator import itemgetter
from typing import Any, Literal
from pydantic import BaseModel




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


class MetricSeries(BaseModel):
    """Metric time series exchanged between MCP tools.

    This model is the server-side domain object for one metric curve. It keeps
    the raw points together with optional selection state so multiple tools can
    cooperate without the model having to reconstruct intermediate context.

    Attributes:
        run_id:
            Optional MLflow run identifier that owns this series.
        experiment_id:
            Optional MLflow experiment identifier associated with the run.
        metric_key:
            Name of the metric, for example ``"val_loss"``.
        points:
            Time series points. Each point is a plain dictionary containing at
            least ``step`` and ``value``, plus optional extra metadata such as
            ``timestamp_ms``.
        selected_step:
            Optional step currently selected on this series, for example the
            step where a reference metric reached its minimum.
    """

    run_id: str | None = None
    experiment_id: str | None = None
    metric_key: str
    points: list[dict[str, Any]]

    # we need this because we want to plot the optimal value of the series based on the 
    # minimal or maximaal (or watherver) value based on the reference series, so we need
    # to save the information somewhere.
    selected_step: int | None = None

    @cached_property
    def points_by_step(self) -> dict[int, dict[str, Any]]:
        """Index points by step for fast lookup of selected points."""
        return {int(point["step"]): point for point in self.points}

    def min(self) -> dict[str, Any]:
        """Return the point with the minimum ``value`` in the series."""
        if not self.points:
            raise ValueError(
                f"Series '{self.metric_key}' does not contain any points."
            )
        return min(self.points, key=itemgetter("value"))

    def max(self) -> dict[str, Any]:
        """Return the point with the maximum ``value`` in the series."""
        if not self.points:
            raise ValueError(
                f"Series '{self.metric_key}' does not contain any points."
            )
        return max(self.points, key=itemgetter("value"))
    
    def get_point(self, step: int) -> dict[str, Any]:
        """Return the point at the specified step."""
        if not self.points:
            raise ValueError(
                f"Series '{self.metric_key}' does not contain any points."
            )
        return self.points_by_step.get(step)

    def argmin(self) -> int:
        """Return the step whose point has the minimum ``value``."""
        return int(self.min()["step"])

    def argmax(self) -> int:
        """Return the step whose point has the maximum ``value``."""
        return int(self.max()["step"])

    def set_selected_step(self, step: int) -> None:
        """Set ``selected_step`` after validating that the step exists."""
        if step in self.points_by_step:
            self.selected_step = step
            return
        raise ValueError(f"Step {step} was not found in series '{self.metric_key}'.")

    def get_selected_point(self) -> dict[str, Any] | None:
        """Return the point matching ``selected_step``, if one is selected."""
        if self.selected_step is None:
            return None
        return self.get_point(self.selected_step)
    
    def get_series(self) -> tuple[list[int], list[float]]:
        """Return the series as parallel lists of steps and values."""
        if not self.points:
            raise ValueError(
                f"Series '{self.metric_key}' does not contain any points."
            )
        steps = [point["step"] for point in self.points]
        values = [point["value"] for point in self.points]
        return steps, values

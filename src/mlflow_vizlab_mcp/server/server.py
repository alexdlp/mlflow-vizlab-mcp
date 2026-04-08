import os
import re
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import matplotlib
from fastmcp import FastMCP

from mlflow_vizlab_mcp.client import (
    InvalidTrackingUri,
    MissingTrackingUri,
    MLflowDataClient,
)
from mlflow_vizlab_mcp.client.client import ExperimentView
from mlflow_vizlab_mcp.server.models import ErrorResponse, MetricSeries

matplotlib.use("Agg")
import matplotlib.pyplot as plt

mcp = FastMCP("MLflowVizLab")
mlflow_client = MLflowDataClient(
    output_dir=os.getenv("MLFLOW_VIZLAB_OUTPUT_DIR"),
)


def missing_tracking_uri_response() -> dict[str, Any]:
    """Return the canonical MCP payload for a missing tracking URI."""
    return ErrorResponse(
        error_code="missing_tracking_uri",
        message="MLflow tracking URI is not configured. Call set_tracking_uri first.",
        hint="Pass a valid MLflow tracking URI to set_tracking_uri before retrying.",
    ).model_dump()


def require_output_dir() -> ErrorResponse | None:
    """Return a structured error when the server has no active output directory."""
    if mlflow_client.output_dir is not None:
        return None
    return ErrorResponse(
        error_code="missing_output_dir",
        message="Output directory is not configured. Call set_output_dir first.",
        hint="Pass a valid writable directory path to set_output_dir before retrying.",
    )


def _slugify_plot_name(value: str) -> str:
    """Convert an arbitrary title into a filesystem-friendly slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "metric-series"


@mcp.tool(description="Set the active MLflow tracking URI for this MCP server process.")
def set_tracking_uri(
    tracking_uri: str | None = None,
    host: str | None = None,
    port: int | None = None,
    scheme: str = "http",
) -> dict[str, Any]:
    """Configure the MLflow tracking URI used by this MCP server process.

    This tool is the entry point for telling the server where MLflow lives.
    It accepts either a direct URI or enough structured pieces to build one.
    The normalization rules live in ``MLflowDataClient.set_tracking_uri``.

    Supported examples:
    - ``tracking_uri="http://127.0.0.1:5000"``
    - ``tracking_uri="localhost:5000"``
    - ``tracking_uri="5000"``
    - ``host="mlflow.internal", port=5000``

    Args:
        tracking_uri:
            Optional raw tracking URI string or simplified input such as
            ``"5000"`` or ``"localhost:5000"``.
        host:
            Optional hostname used when building the URI from components.
        port:
            Optional port used when building the URI from components.
        scheme:
            URI scheme, typically ``"http"`` or ``"https"``.

    Returns:
        A success payload containing the normalized URI, or an error payload if
        the provided input cannot be parsed into a valid tracking URI.
    """
    try:
        normalized = mlflow_client.set_tracking_uri(
            tracking_uri,
            host=host,
            port=port,
            scheme=scheme,
        )
    except InvalidTrackingUri as exc:
        return ErrorResponse(
            error_code="invalid_tracking_uri",
            message="Failed to parse tracking URI.",
            details=str(exc),
        ).model_dump()

    return {
        "status": "ok",
        "tracking_uri": normalized,
    }


@mcp.tool(description="Get the current MLflow tracking URI configured in this MCP server process.")
def get_tracking_uri() -> dict[str, Any]:
    """Return the tracking URI currently configured in the server.

    This tool is useful both for debugging and for multi-step client flows
    where the LLM needs to know whether the server has already been configured
    before trying to query MLflow.

    Returns:
        A success payload with the active tracking URI, or a structured error
        when no URI has been configured yet.
    """
    if mlflow_client.tracking_uri is None:
        return missing_tracking_uri_response()

    return {
        "status": "ok",
        "tracking_uri": mlflow_client.tracking_uri,
    }


@mcp.tool(description="Set the directory where generated plot files should be written.")
def set_output_dir(path: str) -> dict[str, Any]:
    """Configure the output directory used by plotting tools in this process."""
    try:
        normalized = mlflow_client.set_output_dir(path)
    except Exception as exc:
        return ErrorResponse(
            error_code="invalid_output_dir",
            message="Failed to configure output directory.",
            details=str(exc),
        ).model_dump()

    return {
        "status": "ok",
        "output_dir": normalized,
    }


@mcp.tool(description="Get the current output directory configured for generated plot files.")
def get_output_dir() -> dict[str, Any]:
    """Return the output directory currently configured in the server."""
    missing_output_dir = require_output_dir()
    if missing_output_dir is not None:
        return missing_output_dir.model_dump()

    return {
        "status": "ok",
        "output_dir": mlflow_client.output_dir,
    }


@mcp.tool(description="List MLflow experiments from the configured tracking server.")
def list_experiments(
    max_results: int = 100,
    view: ExperimentView = "active_only",
    filter_string: str | None = None,
) -> dict[str, Any]:
    """List experiments from the currently configured MLflow tracking server.

    This tool exposes ``MlflowClient.search_experiments`` through the MCP
    server. It only runs after the server has been configured with a tracking
    URI. If that configuration is missing, it returns a structured error that
    the caller can use to recover by calling ``set_tracking_uri`` first.

    Args:
        max_results:
            Maximum number of experiments to request from MLflow.
        view:
            Experiment visibility filter. Supported values are
            ``"active_only"``, ``"deleted_only"``, and ``"all"``.
        filter_string:
            Optional MLflow filter string passed through to the underlying API.

    Returns:
        A success payload containing serialized experiments and the effective
        request context, or an error payload when configuration is missing or
        MLflow raises an exception.
    """
    try:
        experiments = mlflow_client.list_experiments(
            max_results=max_results,
            view=view,
            filter_string=filter_string,
        )
    except MissingTrackingUri:
        return missing_tracking_uri_response()
    except Exception as exc:
        # Surface MLflow failures as structured MCP errors instead of raw exceptions.
        return ErrorResponse(
            error_code="mlflow_request_failed",
            message="Failed to list MLflow experiments.",
            tracking_uri=mlflow_client.tracking_uri,
            details=str(exc),
        ).model_dump()

    return {
        "status": "ok",
        "tracking_uri": mlflow_client.tracking_uri,
        "experiments": experiments,
        "max_results": max_results,
        "view": view,
        "filter_string": filter_string,
    }


@mcp.tool(description="List MLflow runs for one experiment from the configured tracking server.")
def list_runs(
    experiment_id: str,
    max_results: int = 100,
    filter_string: str | None = None,
    order_by: list[str] | None = None,
) -> dict[str, Any]:
    """List runs for a single MLflow experiment.

    Args:
        experiment_id:
            Identifier of the MLflow experiment whose runs should be listed.
        max_results:
            Maximum number of runs to request from MLflow.
        filter_string:
            Optional MLflow filter string passed through to the underlying API.
        order_by:
            Optional MLflow ordering expressions such as
            ``["attributes.start_time DESC"]``.

    Returns:
        A success payload containing a compact serialized list of runs and the
        effective request context, or an error payload when configuration is
        missing or MLflow raises an exception.
    """
    try:
        runs = mlflow_client.list_runs(
            experiment_id,
            max_results=max_results,
            filter_string=filter_string,
            order_by=order_by,
        )
    except MissingTrackingUri:
        return missing_tracking_uri_response()
    except Exception as exc:
        return ErrorResponse(
            error_code="mlflow_request_failed",
            message="Failed to list MLflow runs.",
            tracking_uri=mlflow_client.tracking_uri,
            details=str(exc),
        ).model_dump()

    return {
        "status": "ok",
        "tracking_uri": mlflow_client.tracking_uri,
        "experiment_id": experiment_id,
        "runs": runs,
        "max_results": max_results,
        "filter_string": filter_string,
        "order_by": order_by,
    }


@mcp.tool(
    description="Get a single MLflow run by run_id, including metadata, metrics, params, and tags."
)
def get_run(run_id: str) -> dict[str, Any]:
    """Fetch a single MLflow run from the currently configured tracking server.

    This tool is the MCP wrapper around ``MlflowClient.get_run``. It requires
    the server to have an active tracking URI and returns a serialized run
    payload that is easier for an LLM client to consume than the raw MLflow
    entity object.

    Args:
        run_id:
            Identifier of the MLflow run to fetch.

    Returns:
        A success payload containing the serialized run and the effective
        tracking URI, or an error payload when configuration is missing or
        MLflow raises an exception.
    """
    try:
        run = mlflow_client.get_run(run_id)
    except MissingTrackingUri:
        return missing_tracking_uri_response()
    except Exception as exc:
        # Preserve the failing run identifier to make client-side recovery easier.
        return ErrorResponse(
            error_code="mlflow_request_failed",
            message="Failed to fetch MLflow run.",
            tracking_uri=mlflow_client.tracking_uri,
            run_id=run_id,
            details=str(exc),
        ).model_dump()

    return {
        "status": "ok",
        "tracking_uri": mlflow_client.tracking_uri,
        "run": run,
    }


@mcp.tool(
    description="Get temporal metric series for a single MLflow run. If metric_keys is omitted, all available run metrics are fetched."
)
def get_run_metric_history(
    run_id: str,
    metric_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch metric history series for one MLflow run.

    Args:
        run_id:
            Identifier of the MLflow run to inspect.
        metric_keys:
            Optional list of metric keys to fetch. When omitted, all metrics
            present in the run snapshot are fetched automatically.

    Returns:
        A success payload containing the available metric names together with
        the requested temporal series, or an error payload when configuration
        is missing or MLflow raises an exception.
    """
    try:
        history = mlflow_client.get_run_metric_history(run_id, metric_keys)
    except MissingTrackingUri:
        return missing_tracking_uri_response()
    except Exception as exc:
        return ErrorResponse(
            error_code="mlflow_request_failed",
            message="Failed to fetch MLflow run metric history.",
            tracking_uri=mlflow_client.tracking_uri,
            run_id=run_id,
            details=str(exc),
        ).model_dump()

    serialized_series = [
        MetricSeries(
            run_id=history["run_id"],
            experiment_id=history["experiment_id"],
            metric_key=series["metric_key"],
            points=series["points"],
        ).model_dump()
        for series in history["series"]
    ]

    return {
        "status": "ok",
        "tracking_uri": mlflow_client.tracking_uri,
        "run_id": history["run_id"],
        "experiment_id": history["experiment_id"],
        "available_metrics": history["available_metrics"],
        "series": serialized_series,
    }


@mcp.tool(
    description=(
        "Select one point from a reference metric series using min, max, or an "
        "explicit step, then extract aligned points from one or more target series."
    )
)
def select_points_by_reference(
    reference_series: MetricSeries,
    target_series: list[MetricSeries] | None = None,
    selection_mode: Literal["min", "max"] = "min",
    step: int | None = None,
) -> dict[str, Any]:
    """Select aligned metric points from one or more series.

    This tool is intentionally pure: it operates on series payloads that were
    already fetched elsewhere, for example via ``get_run_metric_history``.

    Args:
        reference_series:
            Series used to choose the anchor point.
        target_series:
            Optional list of series whose points should be extracted at the same
            step as the selected reference point.
        selection_mode:
            Rule used to select the reference point when ``step`` is not
            provided. Supported values are ``"min"`` and ``"max"``.
        step:
            Explicit step to select. When provided, it overrides
            ``selection_mode``.

    Returns:
        A success payload with the selected reference point and the aligned
        points from each target series, or a structured error when the
        selection cannot be resolved.
    """
    try:
        if step is not None:
            reference_series.set_selected_step(step)
        elif selection_mode == "min":
            reference_series.set_selected_step(reference_series.argmin())
        else:
            reference_series.set_selected_step(reference_series.argmax())
    except ValueError as exc:
        return ErrorResponse(
            error_code="invalid_series_selection",
            message="Failed to resolve a reference point from the provided series.",
            details=str(exc),
        ).model_dump()

    effective_selection_mode = "step" if step is not None else selection_mode
    selected_step = reference_series.selected_step
    aligned_target_points = []

    for series in target_series or []:
        try:
            series.set_selected_step(selected_step)
        except ValueError:
            series.selected_step = selected_step

        aligned_target_points.append(
            {
                "run_id": series.run_id,
                "experiment_id": series.experiment_id,
                "metric_key": series.metric_key,
                "selected_step": series.selected_step,
                "selected_point": series.get_selected_point(),
            }
        )

    return {
        "status": "ok",
        "selection_mode": effective_selection_mode,
        "selected_step": selected_step,
        "reference_series": {
            "run_id": reference_series.run_id,
            "experiment_id": reference_series.experiment_id,
            "metric_key": reference_series.metric_key,
            "selected_step": reference_series.selected_step,
            "selected_point": reference_series.get_selected_point(),
        },
        "target_series": aligned_target_points,
    }


@mcp.tool(
    description=(
        "Plot one or more metric series and optionally highlight the selected "
        "points of reference series."
    )
)
def plot_metric_series(
    series: list[MetricSeries],
    reference_series: MetricSeries | None = None,
    title: str = "Metric Series",
    x_label: str = "step",
    y_label: str = "value",
    filename: str | None = None,
) -> dict[str, Any]:
    """Plot metric series and save the resulting figure to ``output_dir``.

    Args:
        series:
            Series to draw as lines.
        reference_series:
            Optional series whose ``get_selected_point()`` should be highlighted as
            a scatter marker on top of the plot.
        title:
            Plot title.
        x_label:
            Label for the horizontal axis.
        y_label:
            Label for the vertical axis.
        filename:
            Optional PNG filename. When omitted, one is generated from
            ``title``.

    Returns:
        A success payload with the saved file path and a summary of plotted
        lines and highlighted points, or a structured error payload when the
        plot cannot be generated.
    """
    missing_output_dir = require_output_dir()
    if missing_output_dir is not None:
        return missing_output_dir.model_dump()

    if not series:
        return ErrorResponse(
            error_code="invalid_plot_series",
            message="At least one metric series is required to generate a plot.",
        ).model_dump()

    resolved_filename = filename or f"{_slugify_plot_name(title)}-{uuid4().hex[:8]}.png"
    output_path = Path(mlflow_client.output_dir) / resolved_filename

    fig, ax = plt.subplots()
    plotted_series = []
    highlighted_point = None


    try:
        for metric_series in series:
            steps, values = metric_series.get_series()
   
            plotted_series.append(metric_series.metric_key)
            label = f"{metric_series.metric_key} (min={metric_series.get_selected_point()["value"]:.4f})" if reference_series else f"{metric_series.metric_key}"

            ax.plot(steps, values, color = metric_series.color, label=label)
       
            if reference_series:
                selected_point = reference_series.get_selected_point()
                if not selected_point:
                    raise ErrorResponse(
                        error_code="invalid_reference_selection",
                        message=(
                            f"Reference series '{reference_series.metric_key}' does not have a valid selected point to highlight."
                        ),
                    )
                
                else:
                    ax.scatter(
                        selected_point["step"],
                        selected_point["value"],
                        color = metric_series.color,
                        s=50,
                        zorder=5,
                    )
                    highlighted_point = {
                        "metric_key": reference_series.metric_key,
                        "selected_step": reference_series.selected_step,
                        "selected_point": selected_point,
                    }

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, alpha=0.5)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    except Exception as exc:
        return ErrorResponse(
            error_code="plot_generation_failed",
            message="Failed to generate metric series plot.",
            details=str(exc),
        ).model_dump()
    finally:
        plt.close(fig)

    return {
        "status": "ok",
        "output_dir": mlflow_client.output_dir,
        "file_path": str(output_path),
        "title": title,
        "series": plotted_series,
        "highlighted_point": highlighted_point,
    }


if __name__ == "__main__":
    mcp.run(transport = "stdio")

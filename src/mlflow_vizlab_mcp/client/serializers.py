from datetime import UTC, datetime
from typing import Any

from mlflow.entities import Experiment, Metric, Run


def to_iso8601(timestamp_ms: int | None) -> str | None:
    """Convert MLflow millisecond timestamps to ISO 8601 UTC strings.

    MLflow commonly exposes timestamps as epoch milliseconds. That format is
    fine for machines but awkward for both humans and LLMs. This helper turns
    those integers into normalized UTC strings ending in ``Z``.

    Args:
        timestamp_ms:
            Millisecond timestamp returned by MLflow, or ``None`` when the
            field is not set.

    Returns:
        An ISO 8601 UTC string such as ``"2025-04-01T10:30:00Z"``, or
        ``None`` if no timestamp was provided.

    Example:
        ```python
        to_iso8601(1711965600000)
        ```

        Result:

        ```python
        "2024-04-01T10:00:00Z"
        ```
    """
    if timestamp_ms is None:
        return None
    return (
        datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC)
        .isoformat()
        .replace("+00:00", "Z")
    )


def serialize_experiment(experiment: Experiment) -> dict[str, Any]:
    """Convert an MLflow ``Experiment`` entity into a plain dictionary.

    The returned payload keeps only the fields that are most relevant for the
    MCP use case: identifiers, naming, lifecycle information, artifact
    location, timestamps, and tags.

    Args:
        experiment:
            MLflow ``Experiment`` entity returned by the MLflow client.

    Returns:
        A JSON-friendly dictionary ready to be returned by an MCP tool.

    Example:
        ```python
        serialize_experiment(experiment)
        ```

        Result shape:

        ```python
        {
            "experiment_id": "...",
            "name": "...",
            "artifact_location": "...",
            "lifecycle_stage": "...",
            "creation_time": "...",
            "last_update_time": "...",
            "tags": {...},
        }
        ```
    """
    return {
        "experiment_id": experiment.experiment_id,
        "name": experiment.name,
        "artifact_location": experiment.artifact_location,
        "lifecycle_stage": experiment.lifecycle_stage,
        "creation_time": to_iso8601(experiment.creation_time),
        "last_update_time": to_iso8601(experiment.last_update_time),
        "tags": dict(experiment.tags),
    }


def serialize_run(run: Run) -> dict[str, Any]:
    """Convert an MLflow ``Run`` entity into a plain dictionary.

    This serializer flattens the run into a payload that is easier to inspect
    from an MCP client. It includes the run identity and metadata from
    ``run.info`` together with params, metrics, and tags from ``run.data``.

    Args:
        run:
            MLflow ``Run`` entity returned by the MLflow client.

    Returns:
        A JSON-friendly dictionary containing the most useful run fields for
        inspection and downstream reasoning.

    Example:
        ```python
        serialize_run(run)
        ```

        Result shape:

        ```python
        {
            "run_id": "...",
            "run_name": "...",
            "experiment_id": "...",
            "status": "...",
            "lifecycle_stage": "...",
            "artifact_uri": "...",
            "start_time": "...",
            "end_time": "...",
            "metrics": {...},
            "params": {...},
            "tags": {...},
        }
        ```
    """
    return {
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "lifecycle_stage": run.info.lifecycle_stage,
        "artifact_uri": run.info.artifact_uri,
        "start_time": to_iso8601(run.info.start_time),
        "end_time": to_iso8601(run.info.end_time),
        "metrics": dict(run.data.metrics),
        "params": dict(run.data.params),
        "tags": dict(run.data.tags),
    }


def serialize_run_summary(run: Run) -> dict[str, Any]:
    """Convert an MLflow ``Run`` entity into a compact dictionary for listings."""
    return {
        "run_id": run.info.run_id,
        "run_name": run.info.run_name,
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "lifecycle_stage": run.info.lifecycle_stage,
        "start_time": to_iso8601(run.info.start_time),
        "end_time": to_iso8601(run.info.end_time),
        "metrics": dict(run.data.metrics),
        "params": dict(run.data.params),
    }


def serialize_metric_point(metric: Metric) -> dict[str, Any]:
    """Convert one MLflow metric history point into a plain dictionary."""
    return {
        "step": int(metric.step),
        "timestamp_ms": int(metric.timestamp),
        "value": float(metric.value),
    }

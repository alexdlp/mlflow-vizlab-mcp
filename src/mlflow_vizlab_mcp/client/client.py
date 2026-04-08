"""Thin MLflow client wrapper used by the MCP server.

This module isolates the direct interaction with the MLflow Python SDK. The
server layer should not need to know how to normalize tracking URIs, how to
instantiate ``MlflowClient``, or how to serialize MLflow entities into
MCP-friendly dictionaries.

The wrapper keeps the current tracking URI as explicit state and exposes only a
small set of operations that the server currently needs:

- configure the tracking URI
- list experiments
- fetch a run by ID

This module is intentionally small. It is not meant to abstract the entire
MLflow SDK; it is only the integration layer required by the MCP server.
"""

from pathlib import Path
from typing import Any, Literal

from mlflow import MlflowClient
from mlflow.entities import ViewType

from mlflow_vizlab_mcp.client.connection import normalize_tracking_uri
from mlflow_vizlab_mcp.client.serializers import (
    serialize_experiment,
    serialize_metric_point,
    serialize_run,
    serialize_run_summary,
)

# Public view values supported by the MCP server for experiment listing.
ExperimentView = Literal["active_only", "deleted_only", "all"]

# Mapping from MCP-facing view literals to the MLflow SDK constants.
VIEW_TYPES: dict[ExperimentView, int] = {
    "active_only": ViewType.ACTIVE_ONLY,
    "deleted_only": ViewType.DELETED_ONLY,
    "all": ViewType.ALL,
}


class MissingTrackingUri(Exception):
    """Raised when an MLflow operation requires a tracking URI but none exists."""


class MLflowDataClient:
    """Stateful wrapper around ``mlflow.MlflowClient``.

    The server keeps one instance of this class and uses it as the single place
    where the active tracking URI lives. This wrapper is responsible for:

    - normalizing user-provided tracking URI inputs
    - lazily instantiating the underlying ``MlflowClient``
    - resetting the underlying client whenever the tracking URI changes
    - converting MLflow entities into plain dictionaries before returning them

    Args:
        tracking_uri:
            Optional initial tracking URI. If provided, it is normalized through
            ``set_tracking_uri`` so the initialization path and update path use
            the same rules.
    """

    def __init__(
        self,
        tracking_uri: str | None = None,
        output_dir: str | None = None,
    ) -> None:
        self._tracking_uri: str | None = None
        self._output_dir: str | None = None
        self._client: MlflowClient | None = None
        if tracking_uri is not None:
            self.set_tracking_uri(tracking_uri)
        if output_dir is not None:
            self.set_output_dir(output_dir)

    @property
    def tracking_uri(self) -> str | None:
        """Return the currently configured tracking URI, if any."""
        return self._tracking_uri

    @property
    def output_dir(self) -> str | None:
        """Return the directory where plot files should be written, if any."""
        return self._output_dir

    def set_tracking_uri(
        self,
        tracking_uri: str | None = None,
        *,
        host: str | None = None,
        port: int | None = None,
        scheme: str = "http",
    ) -> str:
        """Set and normalize the active tracking URI.

        This method accepts either a direct URI string or enough structured
        components to build one. The actual normalization rules live in
        ``normalize_tracking_uri``.

        Whenever the tracking URI changes, the cached ``MlflowClient`` instance
        is discarded so the next request is guaranteed to use the new endpoint.

        Args:
            tracking_uri:
                Optional direct URI string or shorthand input.
            host:
                Optional hostname used to build a URI from components.
            port:
                Optional port used to build a URI from components.
            scheme:
                URI scheme, typically ``"http"`` or ``"https"``.

        Returns:
            The normalized tracking URI stored in this client instance.
        """
        self._tracking_uri = normalize_tracking_uri(
            tracking_uri,
            host=host,
            port=port,
            scheme=scheme,
        )
        # The underlying SDK client is endpoint-specific, so it must be rebuilt
        # after any tracking URI change.
        self._client = None
        return self._tracking_uri

    def set_output_dir(self, output_dir: str) -> str:
        """Set and normalize the directory used for generated plot files.

        The MCP server keeps this path as part of its process-local state so
        plotting tools can share one destination without repeating it in every
        request. The path is expanded and resolved to an absolute directory.

        Args:
            output_dir:
                User-provided directory path. It may be relative, absolute, or
                use ``~`` for the home directory.

        Returns:
            The normalized absolute directory path stored in this client.
        """
        normalized = Path(output_dir).expanduser().resolve()
        normalized.mkdir(parents=True, exist_ok=True)
        self._output_dir = str(normalized)
        return self._output_dir

    @property
    def client(self) -> MlflowClient:
        """Return the lazily initialized MLflow SDK client.

        The SDK client is only created on first use. This keeps construction of
        ``MLflowDataClient`` cheap and avoids binding to an endpoint before a
        tracking URI has actually been configured.

        Returns:
            The underlying ``MlflowClient`` configured with the current
            tracking URI.

        Raises:
            MissingTrackingUri:
                If no tracking URI has been configured yet.
        """
        if self._tracking_uri is None:
            raise MissingTrackingUri("tracking_uri is not configured")
        if self._client is None:
            self._client = MlflowClient(tracking_uri=self._tracking_uri)
        return self._client

    def list_experiments(
        self,
        *,
        max_results: int = 100,
        view: ExperimentView = "active_only",
        filter_string: str | None = None,
    ) -> list[dict[str, Any]]:
        """List experiments from the active MLflow tracking server.

        This is a thin wrapper around ``MlflowClient.search_experiments`` that
        applies the MCP-facing view mapping and serializes the resulting MLflow
        entities into plain dictionaries.

        Args:
            max_results:
                Maximum number of experiments to retrieve.
            view:
                Experiment visibility filter exposed by the MCP API.
            filter_string:
                Optional MLflow filter expression.

        Returns:
            A list of serialized experiment dictionaries.
        """
        experiments = self.client.search_experiments(
            view_type=VIEW_TYPES[view],
            max_results=max_results,
            filter_string=filter_string or None,
        )
        return [serialize_experiment(experiment) for experiment in experiments]

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Fetch and serialize a single run from the active tracking server.

        Args:
            run_id:
                MLflow run identifier.

        Returns:
            A serialized run dictionary containing metadata, metrics, params,
            and tags.
        """
        run = self.client.get_run(run_id)
        return serialize_run(run)

    def get_run_metric_history(
        self,
        run_id: str,
        metric_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch metric history series for one run.

        If ``metric_keys`` is not provided, the available metric names are
        inferred from the run snapshot and all of them are fetched.

        Args:
            run_id:
                MLflow run identifier.
            metric_keys:
                Optional list of metric keys to fetch. When omitted, all metric
                keys visible in the run snapshot are used.

        Returns:
            A dictionary containing the available metric names together with the
            requested metric series and their points.
        """
        run = self.client.get_run(run_id)
        available_metrics = sorted(run.data.metrics.keys())
        resolved_metric_keys = metric_keys or available_metrics

        series = []
        for metric_key in resolved_metric_keys:
            history = self.client.get_metric_history(run_id, metric_key)
            series.append(
                {
                    "metric_key": metric_key,
                    "points": [serialize_metric_point(point) for point in history],
                }
            )

        return {
            "run_id": run_id,
            "experiment_id": run.info.experiment_id,
            "available_metrics": available_metrics,
            "series": series,
        }

    def list_runs(
        self,
        experiment_id: str,
        *,
        max_results: int = 100,
        filter_string: str | None = None,
        order_by: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List runs for one experiment from the active MLflow tracking server.

        Args:
            experiment_id:
                MLflow experiment identifier.
            max_results:
                Maximum number of runs to retrieve.
            filter_string:
                Optional MLflow run filter expression.
            order_by:
                Optional MLflow ordering expressions, for example
                ``["attributes.start_time DESC"]``.

        Returns:
            A list of compact serialized run dictionaries.
        """
        runs = self.client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=filter_string or "",
            max_results=max_results,
            order_by=order_by,
        )
        return [serialize_run_summary(run) for run in runs]

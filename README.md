# mlflow-vizlab-mcp

MCP server minimo para consultar MLflow.

Estado actual:
- `set_tracking_uri`
- `get_tracking_uri`
- `set_output_dir`
- `get_output_dir`
- `list_experiments`
- `list_runs`
- `get_run`
- `get_run_metric_history`
- `select_points_by_reference`
- `plot_metric_series`

## Desarrollo

```bash
uv sync --all-groups
uv run fastmcp run src/mlflow_vizlab_mcp/server/server.py
```

Configuracion opcional por entorno:

```bash
export MLFLOW_VIZLAB_OUTPUT_DIR="$HOME/Desktop/mlflow-vizlab-plots"
```

Flujo minimo:

```bash
# 1. levantar el MCP
uv run fastmcp run src/mlflow_vizlab_mcp/server/server.py

# 2. configurar tracking_uri desde el cliente MCP con set_tracking_uri(...)

# 3. opcional: configurar donde guardar plots via env o con set_output_dir(...)
```

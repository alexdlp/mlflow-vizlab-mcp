# mlflow-vizlab-mcp

MCP server minimo para consultar MLflow.

Estado actual:
- `set_tracking_uri`
- `get_tracking_uri`
- `list_experiments`
- `get_run`

## Desarrollo

```bash
uv sync --all-groups
uv run fastmcp run src/mlflow_vizlab_mcp/server/server.py
```

Flujo minimo:

```bash
# 1. levantar el MCP
uv run fastmcp run src/mlflow_vizlab_mcp/server/server.py

# 2. configurar tracking_uri desde el cliente MCP con set_tracking_uri(...)
```

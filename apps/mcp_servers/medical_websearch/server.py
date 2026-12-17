"""Servidor MCP `medical-websearch` (FastMCP) con lista blanca de dominios médicos.

Arranque estándar (stdio para OpenCode o clientes MCP):
    uv run python -m apps.mcp_servers.medical_websearch.server

Seguridad aplicada:
- Expone únicamente `search_trusted_medical_web`.
- Solo permite URLs HTTPS en: medlineplus.gov, who.int, ncbi.nlm.nih.gov,
  fda.gov, cima.aemps.es y cdc.gov.
- Limpia HTML y neutraliza patrones de prompt injection indirecto antes de devolver datos.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from fastmcp import FastMCP
except ImportError:  # Compatibilidad con `mcp` SDK 1.x
    from mcp.server.fastmcp import FastMCP

from apps.mcp_servers.medical_websearch.service import (
    ALLOWED_WEBSEARCH_TOOLS,
    TRUSTED_MEDICAL_DOMAINS,
    search_trusted_medical_web_impl,
)

mcp = FastMCP(
    "medical-websearch",
    instructions=(
        "Servidor MCP de búsqueda médica controlada (respaldo del RAG local). "
        "Solo consulta dominios oficiales en lista blanca y devuelve contenido "
        "sanitizado envuelto como dato no confiable (<untrusted_web_result>)."
    ),
)


@mcp.tool(name="search_trusted_medical_web")
def search_trusted_medical_web(
    query: str,
    max_results: int = 3,
    domain_filter: str | None = None,
) -> dict[str, Any]:
    """Busca información médica verificable únicamente en fuentes oficiales permitidas.

    Dominios permitidos: medlineplus.gov, who.int, ncbi.nlm.nih.gov, fda.gov,
    cima.aemps.es y cdc.gov.
    """
    # Cero salida de datos: igual que la aplicación, este servidor no sale a internet sin permiso expreso
    if os.getenv("WEBSEARCH_ENABLED", "false").strip().lower() != "true":
        return {
            "ok": False,
            "error_code": "ERROR_WEBSEARCH_DISABLED",
            "message": "La búsqueda en internet está apagada (WEBSEARCH_ENABLED=false). Usa el RAG local.",
            "allowed_domains": list(TRUSTED_MEDICAL_DOMAINS),
        }
    return search_trusted_medical_web_impl(
        query=query,
        max_results=max_results,
        domain_filter=domain_filter,
    )


__all__ = [
    "ALLOWED_WEBSEARCH_TOOLS",
    "TRUSTED_MEDICAL_DOMAINS",
    "mcp",
    "search_trusted_medical_web",
]


if __name__ == "__main__":
    mcp.run(transport="stdio")

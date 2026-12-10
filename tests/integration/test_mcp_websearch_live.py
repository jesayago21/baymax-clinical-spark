"""Prueba de integración en vivo para `medical-websearch` (ejecutar en el DGX Spark con internet).

Uso en el Spark:
    uv run python tests/integration/test_mcp_websearch_live.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from apps.mcp_servers.medical_websearch.service import (
    is_allowed_medical_url,
    search_trusted_medical_web_impl,
)


def main() -> None:
    print("=== Prueba en vivo: medical-websearch (Dominios Oficiales en Lista Blanca) ===")
    res = search_trusted_medical_web_impl("amoxicilina", max_results=3)
    print(json.dumps(res, indent=2, ensure_ascii=False))

    assert res["ok"], f"Falló búsqueda médica: {res}"
    assert res["total_results"] >= 1, "No se recibieron resultados médicos en vivo."
    for item in res["results"]:
        assert is_allowed_medical_url(item["url"]), f"URL fuera de whitelist: {item['url']}"

    blocked = search_trusted_medical_web_impl("amoxicilina", domain_filter="wikipedia.org")
    assert not blocked["ok"] and blocked["error_code"] == "ERROR_DOMAIN_NOT_ALLOWED"
    print("\n[OK] Prueba en vivo superada: resultados verificados en whitelist y dominio no autorizado bloqueado.")


if __name__ == "__main__":
    main()

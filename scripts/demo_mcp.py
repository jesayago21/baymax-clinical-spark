"""Demostración del protocolo MCP: un cliente habla con los servidores de Baymax como lo haría cualquier agente.

La aplicación llama a las mismas funciones directamente, sin pasar por el protocolo, porque corre en el
mismo proceso. Este script enseña que los dos servidores MCP también funcionan solos, por stdio, con las
mismas protecciones. No necesita internet ni el modelo, y no cambia nada en la base de datos:

    uv run --no-sync python scripts/demo_mcp.py

Muestra: la lista blanca de herramientas, el perfil del paciente que inició sesión, la farmacia, el
rechazo al pedir los datos de otro paciente, el rechazo de una sesión falsa, la búsqueda web apagada y el rechazo de una web no oficial.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from fastmcp import Client  # noqa: E402
from fastmcp.client.transports import StdioTransport  # noqa: E402

from apps.backend.security.session_auth import create_session_token  # noqa: E402


def _env() -> dict[str, str]:
    """Las variables del `.env`, para que el servidor use la misma clave de sesión y la misma base de datos."""
    env = dict(os.environ)
    dotenv = REPO / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.lstrip().startswith("#"):
                env.setdefault(key.strip(), value.split(" #")[0].strip().strip('"'))
    if len(env.get("SESSION_HMAC_SECRET", "")) < 16 or env["SESSION_HMAC_SECRET"].startswith("replace-with"):
        raise SystemExit("Falta SESSION_HMAC_SECRET en .env: arranca antes infra/scripts/04_start_app.sh una vez.")
    env.update(FASTMCP_SHOW_SERVER_BANNER="false", FASTMCP_LOG_LEVEL="WARNING")  # Solo los resultados en pantalla
    return env


def _data(result: Any) -> dict[str, Any]:
    """El resultado como diccionario, sea cual sea la versión de fastmcp."""
    for attr in ("structured_content", "data"):
        value = getattr(result, attr, None)
        if isinstance(value, dict):
            return value.get("result", value) if set(value) == {"result"} else value
    content = getattr(result, "content", result)
    return json.loads(content[0].text)


def _server(module: str, env: dict[str, str]) -> Client:
    return Client(StdioTransport(command=sys.executable, args=["-m", module], env=env, cwd=str(REPO)))


async def main() -> int:
    env = _env()
    os.environ["SESSION_HMAC_SECRET"] = env["SESSION_HMAC_SECRET"]
    token = create_session_token("P-001")
    problems = 0

    def show(title: str, ok: bool, detail: str) -> None:
        nonlocal problems
        problems += not ok
        print(f"  {'bien ' if ok else 'FALLA'}  {title}: {detail}")

    print("Servidor clinica-db (base de datos de la clínica)")
    async with _server("apps.mcp_servers.clinica_db.server", env) as client:
        tools = sorted(t.name for t in await client.list_tools())
        show("herramientas expuestas", len(tools) == 6, ", ".join(tools))

        profile = _data(await client.call_tool("get_patient_profile", {"session_token": token}))
        name = (profile.get("profile") or profile).get("full_name", "?")
        show("perfil del paciente con sesión", bool(profile.get("ok")), f"P-001 = {name}")

        pharmacy = _data(await client.call_tool("check_pharmacy_availability", {"query": "losartán"}))
        show("farmacia", bool(pharmacy.get("ok")), f"{pharmacy.get('total_matches', 0)} resultado(s) para losartán")

        other = _data(
            await client.call_tool("get_patient_profile", {"session_token": token, "requested_patient_id": "P-002"})
        )
        show("pedir los datos de otro paciente", other.get("ok") is False, str(other.get("error_code")))

        fake = _data(await client.call_tool("get_patient_history", {"session_token": token[:-4] + "AAAA"}))
        show("sesión manipulada", fake.get("ok") is False, str(fake.get("error_code")))

    print("\nServidor medical-websearch (solo webs médicas oficiales)")
    async with _server("apps.mcp_servers.medical_websearch.server", {**env, "WEBSEARCH_ENABLED": "false"}) as client:
        tools = sorted(t.name for t in await client.list_tools())
        show("herramientas expuestas", tools == ["search_trusted_medical_web"], ", ".join(tools))
        off = _data(await client.call_tool("search_trusted_medical_web", {"query": "paracetamol"}))
        show("búsqueda apagada, como en el sistema", off.get("error_code") == "ERROR_WEBSEARCH_DISABLED", str(off.get("error_code")))
    # La lista blanca se comprueba antes de salir a internet: encenderla aquí no envía nada
    async with _server("apps.mcp_servers.medical_websearch.server", {**env, "WEBSEARCH_ENABLED": "true"}) as client:
        blocked = _data(
            await client.call_tool("search_trusted_medical_web", {"query": "paracetamol", "domain_filter": "web-cualquiera.com"})
        )
        show("encendida, buscar en una web no oficial", blocked.get("error_code") == "ERROR_DOMAIN_NOT_ALLOWED", str(blocked.get("error_code")))

    print("\nTodo bien." if not problems else f"\n{problems} comprobación(es) fallaron.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

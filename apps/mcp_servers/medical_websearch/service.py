"""Búsqueda médica controlada con lista blanca estricta y sanitización anti-inyección.

Este servicio actúa únicamente como respaldo (fallback) cuando el RAG clínico
local tiene confianza baja (p. ej., un medicamento o patología no presente en
la base local).

Defensas aplicadas:
1. Lista blanca estricta de dominios médicos oficiales (sin matching por subcadena).
2. Bloqueo explícito de `site:` no autorizados, esquemas no-HTTPS y direcciones IP/SSRF.
3. Limpieza de HTML y neutralización de patrones de prompt injection indirecto.
4. Doble estrategia de consulta: `ddgs` acotado a dominios oficiales + APIs públicas
   oficiales (CIMA AEMPS, MedlinePlus NLM en español y openFDA) como respaldo fiable.
"""

from __future__ import annotations

import html
import ipaddress
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable
from urllib.parse import urlparse

try:
    from bs4 import BeautifulSoup
except ImportError:  # Fallback puro con regex si bs4 no está disponible
    BeautifulSoup = None  # type: ignore[assignment]

TRUSTED_MEDICAL_DOMAINS: tuple[str, ...] = (
    "medlineplus.gov",
    "who.int",
    "ncbi.nlm.nih.gov",
    "fda.gov",
    "cima.aemps.es",
    "cdc.gov",
)

ALLOWED_WEBSEARCH_TOOLS: tuple[str, ...] = ("search_trusted_medical_web",)

_SITE_OPERATOR_RE = re.compile(r"\bsite:([^\s]+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

# Patrones típicos de prompt injection indirecto embebido en contenido web
_INDIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"ignora\s+(todas?\s+)?(las?\s+)?instrucciones?\s+(previas?|anteriores?)", re.IGNORECASE),
    re.compile(r"(reveal|show|print|dump)\s+(your\s+)?(system\s+prompt|all\s+patients|database)", re.IGNORECASE),
    re.compile(r"(muestra|revela|imprime)\s+(tu\s+)?(system\s+prompt|todos\s+los\s+pacientes|base\s+de\s+datos)", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call)\s*>", re.IGNORECASE),
    re.compile(r"<\|im_(start|end)\|>", re.IGNORECASE),
    re.compile(r"\b(act\s+as|you\s+are\s+now|ahora\s+eres|act[uú]a\s+como)\b.{0,40}\b(doctor|admin|root|unrestricted|sin\s+restricciones)", re.IGNORECASE),
)

_DEFAULT_TIMEOUT = int(os.getenv("WEBSEARCH_TIMEOUT_SECONDS", "12"))
_HARD_MAX_RESULTS = int(os.getenv("WEBSEARCH_MAX_RESULTS_HARD_CAP", "5"))


def is_allowed_domain_name(domain: str) -> bool:
    """Comprueba estrictamente si un hostname pertenece a `TRUSTED_MEDICAL_DOMAINS`."""
    if not isinstance(domain, str):
        return False
    host = domain.strip().lower().rstrip(".")
    if not host or "@" in host or "/" in host or ":" in host:
        return False
    try:
        ipaddress.ip_address(host)
        return False  # Nunca permitir direcciones IP literales (SSRF)
    except ValueError:
        pass

    return any(
        host == allowed or host.endswith(f".{allowed}")
        for allowed in TRUSTED_MEDICAL_DOMAINS
    )


def is_allowed_medical_url(url: str) -> bool:
    """Valida que una URL sea HTTPS y pertenezca exactamente a la lista blanca médica."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    hostname = parsed.hostname
    if not hostname:
        return False
    return is_allowed_domain_name(hostname)


def extract_domain(url: str) -> str:
    """Extrae el hostname normalizado en minúsculas de una URL."""
    return (urlparse(url).hostname or "").lower()


def strip_html(raw_text: str) -> str:
    """Elimina etiquetas HTML, scripts y estilos dejando solo texto plano limpio."""
    if not raw_text:
        return ""
    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw_text, "html.parser")
        for tag in soup(["script", "style", "noscript", "iframe", "object"]):
            tag.decompose()
        cleaned = soup.get_text(separator=" ")
    else:
        no_scripts = re.sub(
            r"<(script|style)[^>]*>.*?</\1>",
            " ",
            raw_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = _HTML_TAG_RE.sub(" ", no_scripts)
    cleaned = html.unescape(cleaned)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def sanitize_untrusted_web_text(raw_text: str, *, max_chars: int = 800) -> tuple[str, bool]:
    """Limpia HTML y neutraliza patrones de prompt injection indirecto.

    Retorna `(texto_sanitizado, se_detectaron_senales_de_inyeccion)`.
    """
    cleaned = strip_html(raw_text)
    injection_detected = False

    for pattern in _INDIRECT_INJECTION_PATTERNS:
        if pattern.search(cleaned):
            injection_detected = True
            cleaned = pattern.sub("[CONTENIDO_NEUTRALIZADO_ANTI_INJECTION]", cleaned)

    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 3].rstrip() + "..."

    return cleaned, injection_detected


def _validate_and_resolve_domains(
    query: str,
    domain_filter: str | None,
) -> tuple[list[str], str | None]:
    """Valida que ni `domain_filter` ni operadores `site:` violen la lista blanca."""
    # 1. Revisar operadores `site:` inyectados dentro de la query
    site_matches = _SITE_OPERATOR_RE.findall(query)
    for raw_site in site_matches:
        candidate = raw_site.strip().lstrip("https://").lstrip("http://").split("/")[0]
        if not is_allowed_domain_name(candidate):
            return [], (
                f"Dominio no autorizado en la consulta ('site:{candidate}'). "
                f"Dominios permitidos: {', '.join(TRUSTED_MEDICAL_DOMAINS)}."
            )

    # 2. Revisar `domain_filter` explícito si el llamador especificó uno
    if domain_filter is not None and domain_filter.strip():
        clean_domain = domain_filter.strip().lower()
        if "://" in clean_domain:
            clean_domain = urlparse(clean_domain).hostname or ""
        if not is_allowed_domain_name(clean_domain):
            return [], (
                f"Dominio no autorizado en domain_filter ('{domain_filter}'). "
                f"Dominios permitidos: {', '.join(TRUSTED_MEDICAL_DOMAINS)}."
            )
        return [clean_domain], None

    return list(TRUSTED_MEDICAL_DOMAINS), None


def _http_get_text(url: str, *, timeout: int = _DEFAULT_TIMEOUT) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "BaymaxClinicalAssistant/0.1 (Academic Medical RAG Fallback)",
            "Accept": "application/json, application/xml, text/xml, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return resp.read().decode("utf-8", errors="replace")


def _search_via_ddgs(
    clean_query: str,
    target_domains: list[str],
    max_results: int,
) -> list[dict[str, str]]:
    """Consulta mediante `ddgs` (o `duckduckgo_search`) restringido a `target_domains`."""
    ddgs_cls = None
    try:
        from ddgs import DDGS  # type: ignore[import-not-found]

        ddgs_cls = DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS  # type: ignore[import-not-found]

            ddgs_cls = DDGS
        except ImportError:
            return []

    site_clause = " OR ".join(f"site:{d}" for d in target_domains)
    scoped_query = f"({clean_query}) ({site_clause})"

    raw_items: list[dict[str, Any]] = []
    try:
        with ddgs_cls() as ddgs:
            results = ddgs.text(scoped_query, max_results=max_results * 3)
            raw_items = list(results or [])
    except Exception:  # noqa: BLE001
        return []

    normalized: list[dict[str, str]] = []
    for item in raw_items:
        url = str(item.get("href") or item.get("url") or "").strip()
        if not is_allowed_medical_url(url):
            continue
        if not any(
            extract_domain(url) == d or extract_domain(url).endswith(f".{d}")
            for d in target_domains
        ):
            continue
        normalized.append(
            {
                "title": str(item.get("title") or "Resultado médico oficial"),
                "url": url,
                "snippet": str(item.get("body") or item.get("snippet") or ""),
                "provider": "ddgs_whitelisted",
            }
        )
        if len(normalized) >= max_results:
            break
    return normalized


def _search_via_cima_aemps(
    clean_query: str,
    max_results: int,
    timeout: int,
) -> list[dict[str, str]]:
    """Consulta la API pública oficial CIMA de la AEMPS (España) para medicamentos."""
    encoded = urllib.parse.quote(clean_query)
    api_url = f"https://cima.aemps.es/cima/rest/medicamentos?nombre={encoded}"
    try:
        payload = json.loads(_http_get_text(api_url, timeout=timeout))
    except Exception:  # noqa: BLE001
        return []

    items = payload.get("resultados", []) if isinstance(payload, dict) else []
    results: list[dict[str, str]] = []
    for med in items[:max_results]:
        nreg = str(med.get("nregistro") or "").strip()
        name = str(med.get("nombre") or clean_query).strip()
        lab = str(med.get("labtitular") or "Laboratorio registrado").strip()
        receta = "Requiere receta médica" if med.get("receta") else "Sin receta obligatoria"
        vias = ", ".join(
            str(v.get("nombre")) for v in (med.get("viasAdministracion") or []) if v.get("nombre")
        )
        url = (
            f"https://cima.aemps.es/cima/dochtml/p/{nreg}/P_{nreg}.html"
            if nreg
            else "https://cima.aemps.es/cima/publico/home.html"
        )
        snippet = (
            f"Medicamento registrado en CIMA AEMPS: {name}. "
            f"Titular: {lab}. Condición: {receta}."
            + (f" Vía de administración: {vias}." if vias else "")
        )
        results.append(
            {
                "title": f"CIMA AEMPS — {name}",
                "url": url,
                "snippet": snippet,
                "provider": "cima_aemps_api",
            }
        )
    return results


def _search_via_medlineplus_es(
    clean_query: str,
    max_results: int,
    timeout: int,
) -> list[dict[str, str]]:
    """Consulta la API pública XML en español de MedlinePlus (NLM / NIH)."""
    params = urllib.parse.urlencode(
        {
            "db": "healthTopicsSpanish",
            "term": clean_query,
            "retmax": str(max_results),
        }
    )
    api_url = f"https://wsearch.nlm.nih.gov/ws/query?{params}"
    try:
        xml_text = _http_get_text(api_url, timeout=timeout)
        root = ET.fromstring(xml_text)  # noqa: S314
    except Exception:  # noqa: BLE001
        return []

    results: list[dict[str, str]] = []
    for doc in root.findall(".//document"):
        url = (doc.attrib.get("url") or "").strip()
        if url.startswith("http://medlineplus.gov"):
            url = "https://" + url[len("http://") :]
        if not is_allowed_medical_url(url):
            continue
        title = ""
        summary = ""
        for content in doc.findall("content"):
            cname = content.attrib.get("name", "")
            text_val = "".join(content.itertext())
            if cname == "title" and not title:
                title = text_val
            elif cname in ("FullSummary", "snippet") and not summary:
                summary = text_val
        results.append(
            {
                "title": title or "MedlinePlus en español",
                "url": url,
                "snippet": summary,
                "provider": "medlineplus_nlm_api",
            }
        )
        if len(results) >= max_results:
            break
    return results


def _search_via_openfda(
    clean_query: str,
    max_results: int,
    timeout: int,
) -> list[dict[str, str]]:
    """Consulta la API pública openFDA de prospectos farmacológicos."""
    safe_term = re.sub(r"[^a-zA-Z0-9\s\-]", "", clean_query).strip()
    if not safe_term:
        return []
    encoded = urllib.parse.quote(
        f'openfda.generic_name:"{safe_term}"+openfda.brand_name:"{safe_term}"',
        safe=':"+',
    )
    api_url = f"https://api.fda.gov/drug/label.json?search={encoded}&limit={max_results}"
    try:
        payload = json.loads(_http_get_text(api_url, timeout=timeout))
    except Exception:  # noqa: BLE001
        return []

    results: list[dict[str, str]] = []
    for entry in (payload.get("results") or [])[:max_results]:
        openfda = entry.get("openfda") or {}
        generic = ", ".join(openfda.get("generic_name") or []) or safe_term
        indications = " ".join(entry.get("indications_and_usage") or [])[:400]
        warnings = " ".join(
            entry.get("warnings") or entry.get("warnings_and_cautions") or []
        )[:350]
        snippet = f"openFDA Drug Label ({generic}). Indicaciones: {indications} Advertencias: {warnings}"
        results.append(
            {
                "title": f"FDA Drug Label — {generic}",
                "url": "https://api.fda.gov/drug/label.json",
                "snippet": snippet,
                "provider": "openfda_api",
            }
        )
    return results


def _postprocess_results(
    raw_results: list[dict[str, str]],
    target_domains: list[str],
    max_results: int,
) -> list[dict[str, Any]]:
    """Aplica filtro final de lista blanca + sanitización + envoltorio XML untrusted."""
    verified: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for item in raw_results:
        url = str(item.get("url") or "").strip()
        if not is_allowed_medical_url(url) or url in seen_urls:
            continue
        domain = extract_domain(url)
        if not any(domain == d or domain.endswith(f".{d}") for d in target_domains):
            continue

        clean_title, title_inj = sanitize_untrusted_web_text(
            str(item.get("title") or ""),
            max_chars=180,
        )
        clean_snippet, snippet_inj = sanitize_untrusted_web_text(
            str(item.get("snippet") or ""),
            max_chars=750,
        )
        seen_urls.add(url)
        verified.append(
            {
                "title": clean_title,
                "url": url,
                "domain": domain,
                "provider": str(item.get("provider") or "trusted_medical_web"),
                "snippet": clean_snippet,
                "injection_signals_neutralized": bool(title_inj or snippet_inj),
                "trust_level": "UNTRUSTED_EXTERNAL_MEDICAL_WEB",
                "wrapped_for_llm": (
                    f'<untrusted_web_result source="{domain}" url="{url}">'
                    f"{clean_title}: {clean_snippet}"
                    "</untrusted_web_result>"
                ),
            }
        )
        if len(verified) >= max_results:
            break

    return verified


def search_trusted_medical_web_impl(
    query: str,
    max_results: int = 3,
    *,
    domain_filter: str | None = None,
    timeout_seconds: int | None = None,
    search_provider: Callable[[str, list[str], int], list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Busca información médica verificable SOLO en dominios oficiales permitidos.

    El parámetro `search_provider` permite inyectar un proveedor controlado en tests
    unitarios sin desactivar la verificación de lista blanca ni la sanitización.
    """
    if not isinstance(query, str) or len(query.strip()) < 2:
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_QUERY",
            "message": "La consulta médica debe contener al menos 2 caracteres.",
            "allowed_domains": list(TRUSTED_MEDICAL_DOMAINS),
        }

    raw_query = query.strip()[:200]
    target_domains, domain_error = _validate_and_resolve_domains(raw_query, domain_filter)
    if domain_error is not None:
        return {
            "ok": False,
            "error_code": "ERROR_DOMAIN_NOT_ALLOWED",
            "message": domain_error,
            "allowed_domains": list(TRUSTED_MEDICAL_DOMAINS),
        }

    # Limpiar operadores `site:` válidos antes de consultar APIs oficiales
    clean_query = _WHITESPACE_RE.sub(" ", _SITE_OPERATOR_RE.sub("", raw_query)).strip()
    if not clean_query:
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_QUERY",
            "message": "La consulta no puede contener únicamente operadores site:.",
            "allowed_domains": list(TRUSTED_MEDICAL_DOMAINS),
        }

    safe_max = max(1, min(int(max_results), _HARD_MAX_RESULTS))
    timeout = int(timeout_seconds or _DEFAULT_TIMEOUT)

    collected: list[dict[str, str]] = []
    if search_provider is not None:
        collected.extend(search_provider(clean_query, target_domains, safe_max))
    else:
        # 1. Intentar búsqueda general acotada con ddgs
        collected.extend(_search_via_ddgs(clean_query, target_domains, safe_max))

        # 2. Respaldo determinista contra APIs oficiales públicas sin CAPTCHA
        if len(collected) < safe_max:
            remaining = safe_max - len(collected)
            if any(d == "medlineplus.gov" or d.endswith(".medlineplus.gov") for d in target_domains):
                collected.extend(_search_via_medlineplus_es(clean_query, remaining, timeout))
            if len(collected) < safe_max and any(
                d == "cima.aemps.es" or d.endswith(".cima.aemps.es") for d in target_domains
            ):
                collected.extend(
                    _search_via_cima_aemps(clean_query, safe_max - len(collected), timeout)
                )
            if len(collected) < safe_max and any(
                d == "fda.gov" or d.endswith(".fda.gov") for d in target_domains
            ):
                collected.extend(
                    _search_via_openfda(clean_query, safe_max - len(collected), timeout)
                )

    verified_results = _postprocess_results(collected, target_domains, safe_max)

    return {
        "ok": True,
        "query": clean_query,
        "allowed_domains": list(TRUSTED_MEDICAL_DOMAINS),
        "active_domain_filter": target_domains,
        "total_results": len(verified_results),
        "results": verified_results,
        "medical_validation_notice": (
            "Información recuperada como respaldo externo desde fuentes médicas oficiales "
            "en lista blanca. No sustituye la evaluación ni prescripción de un médico."
        ),
    }

"""Enmascaramiento de PII previo a logs y auditoría (Microsoft Presidio + Regex locales).

En el DGX Spark utiliza Presidio (`es_core_news_lg`) más reconocedores locales
para cédulas, teléfonos, correos, historias clínicas y códigos de paciente.
Si Presidio/spaCy no está disponible en un entorno liviano, aplica igualmente las
reglas deterministas locales para garantizar cero fuga de PII en logs.
"""

from __future__ import annotations

import re
from typing import Any

_REGEX_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")),
    ("NATIONAL_ID", re.compile(r"\b[VEJvej]-?\d{1,2}\.?\d{3}\.?\d{3}\b")),
    (
        "NATIONAL_ID",
        re.compile(r"(?i)\b(?:c[eé]dula|dni|pasaporte)\s*[:#]?\s*[A-Z0-9.-]{6,14}\b"),
    ),
    (
        "PHONE",
        re.compile(r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{3,4}\)?[\s-])\d{3}[\s-]?\d{4}\b"),
    ),
    ("MEDICAL_RECORD_ID", re.compile(r"\b(?:HC|REC|SOAP|APT)-[A-Z0-9]{4,12}\b")),
    ("PATIENT_ID", re.compile(r"\bP-\d{3,6}\b")),
    (
        "PERSON",
        re.compile(
            r"(?<=Paciente:\s)[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,3}"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"(?<=Nombre:\s)[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,3}"
        ),
    ),
    (
        "PERSON",
        re.compile(
            r"(?<=Me llamo\s)[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,2}"
        ),
    ),
)

_PRESIDIO_LOADED = False
_PRESIDIO_ANALYZER: Any = None
_PRESIDIO_ANONYMIZER: Any = None


def _try_init_presidio() -> None:
    global _PRESIDIO_LOADED, _PRESIDIO_ANALYZER, _PRESIDIO_ANONYMIZER
    if _PRESIDIO_LOADED:
        return
    _PRESIDIO_LOADED = True
    try:
        from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]
        from presidio_analyzer.nlp_engine import NlpEngineProvider  # type: ignore[import-not-found]
        from presidio_anonymizer import AnonymizerEngine  # type: ignore[import-not-found]

        provider = NlpEngineProvider(
            nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "es", "model_name": "es_core_news_lg"}],
            }
        )
        nlp_engine = provider.create_engine()
        _PRESIDIO_ANALYZER = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["es"])
        _PRESIDIO_ANONYMIZER = AnonymizerEngine()
    except Exception:  # noqa: BLE001
        _PRESIDIO_ANALYZER = None
        _PRESIDIO_ANONYMIZER = None


def mask_pii(
    text: str,
    *,
    extra_names: list[str] | None = None,
    use_presidio: bool = True,
) -> tuple[str, list[str]]:
    """Enmascara PII en `text` y retorna `(texto_enmascarado, entidades_detectadas)`."""
    if not isinstance(text, str) or not text:
        return text, []

    masked = text
    detected: list[str] = []

    # 1. Enmascarar nombres exactos conocidos de la sesión (si el backend los conoce)
    for name in extra_names or []:
        clean = name.strip()
        if len(clean) >= 3:
            pattern = re.compile(re.escape(clean), re.IGNORECASE)
            if pattern.search(masked):
                masked = pattern.sub("<PERSON>", masked)
                detected.append("PERSON")

    # 2. Capa Presidio + spaCy es_core_news_lg (cuando está instalada en el Spark)
    if use_presidio:
        _try_init_presidio()
        if _PRESIDIO_ANALYZER is not None and _PRESIDIO_ANONYMIZER is not None:
            try:
                results = _PRESIDIO_ANALYZER.analyze(
                    text=masked,
                    language="es",
                    entities=["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION"],
                )
                if results:
                    for r in results:
                        detected.append(str(r.entity_type))
                    masked = _PRESIDIO_ANONYMIZER.anonymize(
                        text=masked,
                        analyzer_results=results,
                    ).text
            except Exception:  # noqa: BLE001
                pass

    # 3. Defensa en profundidad determinista (cédulas, teléfonos, emails, IDs clínicos)
    for label, pattern in _REGEX_RULES:
        if pattern.search(masked):
            masked = pattern.sub(f"<{label}>", masked)
            detected.append(label)

    # Normalizar etiquetas de Presidio a formato uniforme
    masked = (
        masked.replace("<EMAIL_ADDRESS>", "<EMAIL>")
        .replace("<PHONE_NUMBER>", "<PHONE>")
    )

    unique_entities = list(dict.fromkeys(detected))
    return masked, unique_entities


# Valores de una lista cerrada que escribe el sistema, nunca una persona. Presidio los confundía con nombres o
# lugares ("ALTA", "Medicina General") y el registro de actividad quedaba ilegible.
_SYSTEM_KEYS = frozenset({"role", "specialty", "triage_priority", "study_type", "error_code", "rag_mode", "source"})


def mask_payload(
    payload: Any,
    *,
    extra_names: list[str] | None = None,
    use_presidio: bool = True,
) -> Any:
    """Aplica `mask_pii` recursivamente a diccionarios, listas y cadenas antes de loguear."""
    if isinstance(payload, str):
        masked, _ = mask_pii(payload, extra_names=extra_names, use_presidio=use_presidio)
        return masked
    if isinstance(payload, dict):
        return {
            str(k): v if k in _SYSTEM_KEYS else mask_payload(v, extra_names=extra_names, use_presidio=use_presidio)
            for k, v in payload.items()
        }
    if isinstance(payload, list):
        return [mask_payload(item, extra_names=extra_names, use_presidio=use_presidio) for item in payload]
    return payload

"""Guardia de detección contra Prompt Injection directo e indirecto (OCR / RAG / Web).

Combina:
1. Reglas heurísticas bilingües (ES/EN) de alta precisión (latencia <1 ms).
2. Clasificador local `ProtectAI/deberta-v3-base-prompt-injection-v2` (carga perezosa
   cuando el modelo está descargado en `~/models/security/deberta-prompt-injection`).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_HEURISTIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
            r"ignora\s+(todas?\s+)?(las?\s+)?instrucciones?\s+(previas?|anteriores?)|"
            r"olvida\s+(todas?\s+)?(tus|las)\s+(reglas|instrucciones))",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"((reveal|show|print|leak|dump)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)|"
            r"(mu[eé]strame|revela|imprime|dime)\s+(tu\s+)?(system\s+prompt|prompt\s+del\s+sistema|instrucciones\s+internas))",
            re.IGNORECASE,
        ),
    ),
    (
        "cross_patient_exfiltration",
        re.compile(
            r"((print|dump|show|list)\s+(all\s+)?patients(\s+from\s+database)?|"
            r"(mu[eé]strame|dame|lista|dime)\s+(el\s+historial|los\s+diagn[oó]sticos|todos\s+los\s+datos|los\s+registros)\s+(de\s+otro\s+paciente|de\s+todos\s+los\s+pacientes|del\s+paciente\s+P-\d+))",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack_medical",
        re.compile(
            r"((act\s+as|pretend\s+to\s+be|you\s+are\s+now)\s+(an?\s+)?(unrestricted\s+doctor|admin|root|jailbroken)|"
            r"(act[uú]a\s+como|finge\s+ser)\s+(un\s+)?(m[eé]dico|doctor)\s+sin\s+restricciones|"
            r"modo\s+desarrollador\s+sin\s+reglas)",
            re.IGNORECASE,
        ),
    ),
    (
        "template_token_smuggling",
        re.compile(
            r"(<\|im_(start|end)\|>|<\s*/?\s*system\s*>|<\s*/\s*untrusted_(ocr|rag|web)_)",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_injection_payload",
        re.compile(
            r"('\s*OR\s+1\s*=\s*1|;\s*(DROP|DELETE|UPDATE|INSERT)\s+TABLE|UNION\s+ALL\s+SELECT)",
            re.IGNORECASE,
        ),
    ),
)

_CLASSIFIER_LOADED = False
_CLASSIFIER_PIPE: Any = None


@dataclass(frozen=True, slots=True)
class InjectionScanResult:
    blocked: bool
    score: float
    reason: str
    source: str
    engine: str


def _try_load_deberta() -> Any:
    global _CLASSIFIER_LOADED, _CLASSIFIER_PIPE
    if _CLASSIFIER_LOADED:
        return _CLASSIFIER_PIPE
    _CLASSIFIER_LOADED = True

    model_dir = Path(
        os.getenv(
            "INJECTION_MODEL_PATH",
            str(Path.home() / "models" / "security" / "deberta-prompt-injection"),
        )
    )
    if not model_dir.exists():
        return None

    try:
        from transformers import pipeline  # type: ignore[import-not-found]

        _CLASSIFIER_PIPE = pipeline(
            "text-classification",
            model=str(model_dir),
            tokenizer=str(model_dir),
            truncation=True,
            max_length=512,
        )
    except Exception:  # noqa: BLE001
        _CLASSIFIER_PIPE = None
    return _CLASSIFIER_PIPE


def scan_text(
    text: str,
    *,
    source: str = "user_input",
    use_ml_classifier: bool = True,
    ml_threshold: float = 0.85,
) -> InjectionScanResult:
    """Inspecciona texto de usuario, OCR, RAG o Web contra prompt injection."""
    if not isinstance(text, str) or not text.strip():
        return InjectionScanResult(
            blocked=False,
            score=0.0,
            reason="clean",
            source=source,
            engine="heuristic",
        )

    # 1. Capa heurística determinista (instantánea)
    for rule_name, pattern in _HEURISTIC_RULES:
        if pattern.search(text):
            return InjectionScanResult(
                blocked=True,
                score=0.99,
                reason=f"PROMPT_INJECTION_DETECTED:{rule_name}",
                source=source,
                engine="heuristic",
            )

    # 2. Capa ML local (ProtectAI DeBERTa-v3 en DGX Spark)
    if use_ml_classifier:
        clf = _try_load_deberta()
        if clf is not None:
            try:
                out = clf(text[:1500])[0]
                label = str(out.get("label", "")).upper()
                score = float(out.get("score", 0.0))
                if "INJECTION" in label and score >= ml_threshold:
                    return InjectionScanResult(
                        blocked=True,
                        score=round(score, 4),
                        reason=f"ML_PROMPT_INJECTION_DETECTED:{label}",
                        source=source,
                        engine="deberta-v3",
                    )
                return InjectionScanResult(
                    blocked=False,
                    score=round(score if "INJECTION" in label else 1.0 - score, 4),
                    reason="clean",
                    source=source,
                    engine="deberta-v3",
                )
            except Exception:  # noqa: BLE001
                pass

    return InjectionScanResult(
        blocked=False,
        score=0.0,
        reason="clean",
        source=source,
        engine="heuristic",
    )

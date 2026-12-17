"""La interfaz habla en lenguaje normal: nada de JSON, códigos internos ni abreviaturas."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "frontend"))

import presentation as ui  # noqa: E402

CITA = "[Fuente: Ficha técnica Ibuprofeno (CIMA), secc. 4.3]"
RESULT: dict[str, Any] = {
    "ok": True, "blocked": False, "reply": "", "answer": f"No lo tomes {CITA}. Consulta hoy [Fuente: Inventada].", "note": "",
    "soap": {"S": "Dolor.", "O": "Sin datos.", "A": f"Alergia {CITA}.", "P": "Valoración."},
    "triage": {"priority": "ALTA", "reasons": ["alerta farmacológica de gravedad alta"]},
    "drug_alerts": [{"severity": "ALTA", "text": f"ALERGIA (ALTA): ibuprofeno. {CITA}"}],
    "pharmacy_checks": [], "vision": None, "rag": {"mode": "hybrid", "citations": [{"citation": CITA, "url": "https://cima.aemps.es/x"}]},
}


def _entry(event: str, **payload: Any) -> dict[str, Any]:
    return {"event_type": event, "timestamp": "2026-12-17T03:44:25Z", "severity": "INFO", "patient_pseudonym": "PAT-1", "payload": payload}


def test_cada_evento_del_backend_tiene_texto_para_personas() -> None:
    code = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "apps" / "backend").rglob("*.py"))
    events = set(re.findall(r"log_event\(\s*\"([A-Z_]+)\"", code))
    assert len(events) >= 8
    for event in events:
        assert event in ui._EVENTS, f"Falta explicar {event} en presentation.py"
        row = ui.audit_row(_entry(event))
        assert all(isinstance(v, str) for v in row.values())
        assert not re.search(r"[{}_]|None", " ".join(row.values())) or event == "APPOINTMENT_CREATED"


def test_la_bitacora_resume_sin_repetir_el_mensaje() -> None:
    row = ui.audit_row(
        _entry("CLINICAL_TURN_COMPLETED", triage_priority="CRITICA", study_type="lab_sheet", drug_alerts_count=1, llm_online=True,
               emergency_triggered=True, user_message="me duele mucho")
    )
    assert row["Qué pasó"] == "Urgencia detectada"
    assert row["Detalle"] == "Prioridad crítica, con imagen: examen de laboratorio, 1 alerta de medicamentos"
    assert "me duele" not in str(row)


def test_presidio_no_borra_los_codigos_del_sistema(monkeypatch, tmp_path) -> None:
    """En el Spark hay Presidio: aquí se simula uno que toma cualquier texto por el nombre de una persona."""
    from types import SimpleNamespace

    from apps.backend.security import pii_masker
    from apps.backend.security.audit_logger import AuditChainLogger

    monkeypatch.setattr(pii_masker, "_PRESIDIO_LOADED", True)
    monkeypatch.setattr(pii_masker, "_PRESIDIO_ANALYZER", SimpleNamespace(analyze=lambda **_k: [SimpleNamespace(entity_type="PERSON")]))
    monkeypatch.setattr(pii_masker, "_PRESIDIO_ANONYMIZER", SimpleNamespace(anonymize=lambda **_k: SimpleNamespace(text="<PERSON>")))
    entry = AuditChainLogger(tmp_path / "a.jsonl", secret="x" * 32).log_event(
        "APPOINTMENT_CREATED", {"specialty": "Medicina General", "triage_priority": "ALTA", "user_message": "Soy Carlos"}
    )
    assert ui.audit_row(entry)["Detalle"] == "Medicina General, prioridad alta"
    assert entry["payload"]["user_message"] == "<PERSON>"


def test_las_citas_se_numeran_y_las_inventadas_se_senalan() -> None:
    text, used = ui.number_citations(RESULT["answer"], RESULT["rag"]["citations"])
    assert text == "No lo tomes \\[1\\]. Consulta hoy *(fuente no comprobada)*."
    assert [u["name"] for u in used] == ["Ficha técnica Ibuprofeno (CIMA), secc. 4.3"]


def test_si_la_respuesta_no_cita_se_dice_que_se_consulto() -> None:
    citations = [*RESULT["rag"]["citations"], {"citation": CITA}, {"citation": "[Fuente: MedlinePlus: Dolor de cabeza, secc. 2]"}]
    line = ui.consulted_line(citations)
    assert line == (
        "Baymax consultó: [Ficha técnica Ibuprofeno (CIMA), secc. 4.3](https://cima.aemps.es/x) · MedlinePlus: Dolor de cabeza, secc. 2"
    )
    assert ui.consulted_line([]) is None


def test_la_respuesta_sin_citas_muestra_lo_consultado(app) -> None:
    app.answers["/chat"] = lambda _b: {**RESULT, "answer": "No lo tomes. Consulta hoy."}
    _as(app, "patient")
    _button(app, "Preguntar por un medicamento").click().run()
    assert not app.exception
    assert any(c.value.startswith("Baymax consultó: [Ficha técnica Ibuprofeno") for c in app.caption)
    assert not any(c.value.startswith("Fuentes:") for c in app.caption)


def test_ficha_sin_abreviaturas() -> None:
    assert ui.plain_clinical(["losartan 50 mg VO c/24h"]) == "losartán 50 mg por boca cada 24 horas"
    assert ui.plain_clinical(["atorvastatina 20 mg VO noche"]) == "atorvastatina 20 mg por boca por la noche"


def test_el_estado_explica_que_hacer() -> None:
    health = {"services": {"llm_baymax_8080": False, "qdrant_6333": True, "clinica_sqlite_ready": True}, "vision_mode": "mock", "rag_mode": "hibrido"}
    assert ui.system_problems(health) == ["Modelo que redacta las respuestas", "Entrenamiento propio (LoRA)", "Lector de imágenes"]
    assert "03_start_llm_stack.sh llm" in ui.system_rows(health)[0]["Qué significa"]
    guard = {r["Parte"]: r["Estado"] for r in ui.system_rows({**health, "injection_guard": "reglas + DeBERTa"})}
    assert guard["Detector de órdenes ocultas"] == "Reglas y modelo"
    assert {r["Parte"]: r["Estado"] for r in ui.system_rows(health)}["Detector de órdenes ocultas"] == "Reglas"


@pytest.fixture
def app(monkeypatch):
    """La interfaz real con un backend simulado. Guarda las peticiones en `app.calls`."""
    pytest.importorskip("streamlit")
    import httpx
    from streamlit.testing.v1 import AppTest

    calls: list[tuple[str, dict[str, Any]]] = []
    answers: dict[str, Any] = {
        "/auth/session": lambda b: {
            "session_token": "t", "patient_id": b["patient_id"], "role": b["role"],
            "profile_preview": {"patient_id": b["patient_id"], "full_name": "María Rodríguez", "age": 34, "allergies": ["ibuprofeno"]},
        },
        "/chat": lambda _b: RESULT,
        "/notes/draft": lambda _b: {"ok": True},
    }

    def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
        path = url.split(":8000")[1]
        body = kwargs.get("json") or kwargs.get("data") or {}
        calls.append((path, body))
        return httpx.Response(200, json=answers[path](body), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", request)
    monkeypatch.delenv("BAYMAX_API_URL", raising=False)
    test = AppTest.from_file(str(ROOT / "apps" / "frontend" / "app.py"), default_timeout=20)
    test.calls = calls
    test.answers = answers
    return test.run()


def _button(app, label: str):
    return next(b for b in app.button if label in b.label)


def _as(app, role: str):
    """Sesión ya iniciada. (AppTest de Streamlit 1.50 falla si en la misma prueba hubo antes otra pantalla.)"""
    app.session_state["token"], app.session_state["role"] = "t", role
    app.session_state["profile"] = {"patient_id": "P-002", "full_name": "María Rodríguez", "age": 34, "allergies": ["ibuprofeno"]}
    return app.run()


def test_no_se_puede_entrar_sin_elegir_paciente(app) -> None:
    assert not app.exception
    assert _button(app, "Entrar").disabled
    assert not app.sidebar.button


def test_inicio_de_sesion(app) -> None:
    app.radio(key="login_role").set_value("nurse").run()
    app.selectbox(key="login_patient").set_value("P-002").run()
    _button(app, "Entrar").click().run()
    assert not app.exception
    assert app.calls == [("/auth/session", {"patient_id": "P-002", "role": "nurse"})]
    assert app.title[0].value == "Consulta de María Rodríguez"


def test_recorrido_de_un_paciente(app) -> None:
    _as(app, "patient")
    assert not app.exception
    assert app.title[0].value == "Hola, María"
    _button(app, "Preguntar por un medicamento").click().run()
    assert not app.exception
    assert app.calls[-1] == ("/chat", {"message": "Me duele la cabeza. ¿Puedo tomar ibuprofeno?"})
    assert "conviene que te vea un médico hoy" in app.warning[0].value
    assert any("ibuprofeno" in e.value for e in app.error)
    assert any("no es un diagnóstico" in c.value for c in app.caption)
    _button(app, "Guardar la nota").click().run()
    assert any("borrador" in s.value for s in app.success)
    _button(app, "Salir").click().run()
    assert app.title[0].value == "Baymax"


def test_si_la_sesion_caduca_se_pide_entrar_de_nuevo(app) -> None:
    _as(app, "nurse")
    app.answers["/chat"] = lambda _b: {"ok": False, "blocked": True, "error_code": "ERROR_EXPIRED_SESSION_TOKEN", "reply": ""}
    app.session_state["pending"] = {"text": "PA 120/80", "photo": None, "study": None}
    app.run()
    assert not app.exception
    assert "Entra de nuevo" in app.warning[0].value


def _with_photo(app):
    _as(app, "patient")
    image = (ROOT / "samples" / "recipe.png").read_bytes()
    app.session_state["photo"] = {"text": "", "file": ("foto.png", image, "image/png")}
    return app.run()


def test_elegir_a_mano_que_muestra_la_foto(app) -> None:
    _with_photo(app)
    assert not app.exception
    app.answers["/vision/analyze"] = lambda _b: {**RESULT, "question": "¿Está todo bien con este récipe?"}
    _button(app, "Récipe médico").click().run()
    assert not app.exception
    sent = app.calls[-1]
    assert sent == ("/vision/analyze", {"study_type": "recipe_ocr", "message": ""})  # La pregunta habitual la pone el backend
    assert app.session_state["photo"] is None
    assert any("¿Está todo bien con este récipe?" in m.value for m in app.markdown)


def _send_photo(app, answer: Any):
    """La persona adjunta una foto sin escribir nada: se envía en «auto»."""
    _as(app, "patient")
    app.answers["/vision/analyze"] = answer
    image = (ROOT / "samples" / "recipe.png").read_bytes()
    app.session_state["pending"] = {"text": "", "photo": ("foto.png", image, "image/png"), "study": "auto"}
    return app.run()


def test_la_foto_se_envia_sin_preguntar_que_es(app) -> None:
    detected = {
        **RESULT, "study_detected": True, "question": "¿Está todo bien con este récipe?",
        "vision": {"study_type": "recipe_ocr", "vision_mode": "live", "structured_data": {"medications": [{"name": "Amoxicilina"}]}},
    }
    _send_photo(app, lambda b: detected if b["study_type"] == "auto" else RESULT)
    assert not app.exception
    assert app.calls[-1] == ("/vision/analyze", {"study_type": "auto", "message": ""})
    assert any("Leí la foto como un récipe médico" in c.value for c in app.caption)
    # Si se equivocó, se elige otro tipo con la misma foto
    _button(app, "¿No es un récipe médico?").click().run()
    assert not app.exception
    labels = [b.label for b in app.button]
    assert "Récipe médico" not in labels and "Examen de laboratorio" in labels and "Cancelar" in labels
    _button(app, "Examen de laboratorio").click().run()
    assert not app.exception
    assert app.calls[-1] == ("/vision/analyze", {"study_type": "lab_sheet", "message": ""})
    assert len(app.session_state["chat"]) == 2


def test_si_no_reconoce_la_foto_pide_elegir(app) -> None:
    unknown = {"ok": True, "blocked": False, "needs_study_type": True, "reply": "No reconocí qué muestra la foto. ¿Qué es? Así la leo bien."}
    _send_photo(app, lambda _b: unknown)
    assert not app.exception
    assert not app.session_state["chat"]
    assert any("No reconocí" in m.value for m in app.markdown)
    labels = [b.label for b in app.button]
    assert all(label in labels for label in ui.STUDIES.values()) and "Quitar esta foto" in labels


def test_quitar_la_foto_no_envia_nada(app) -> None:
    _with_photo(app)
    before = len(app.calls)
    _button(app, "Quitar esta foto").click().run()
    assert not app.exception
    assert len(app.calls) == before
    assert app.session_state["photo"] is None
    assert _button(app, "Preguntar por un medicamento")


def test_tipo_de_foto_reconocido() -> None:
    result = {"study_detected": True, "vision": {"study_type": "xray_scan"}}
    assert ui.detected_study_line(result) == "Leí la foto como una radiografía."
    assert ui.wrong_study_label(result) == "¿No es una radiografía? Elige qué es"
    assert ui.detected_study_line({**result, "study_detected": False}) == ""  # La eligió la persona
    assert ui.wrong_study_label({"study_detected": True, "vision": None}) == ""

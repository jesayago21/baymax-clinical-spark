"""Triaje determinista, zero data egress y formato de contexto compartido con el entrenamiento."""

from __future__ import annotations

import pytest

from apps.backend.orchestrator.context import assemble_turn, build_safe_web_query
from apps.backend.orchestrator.prompting import build_user_content
from apps.backend.orchestrator.triage import detect_red_flags, evaluate_triage
from apps.backend.rag.retriever import ClinicalHybridRetriever
from apps.backend.security.output_guard import enforce_clinical_output_guard

EMERGENCIAS = [
    ("Siento un dolor muy fuerte y opresivo en el pecho que se me corre al brazo izquierdo y estoy sudando frío", "chest_pain_cardiac"),
    ("Me aprieta el pecho y me falta el aire", "chest_pain_cardiac"),
    ("Paciente con dolor torácico opresivo irradiado a mandíbula", "chest_pain_cardiac"),
    ("Mi papá de repente no puede levantar el brazo derecho y tiene la boca torcida", "stroke_fast_signs"),
    ("Me tomé una pastilla y se me están hinchando los labios", "anaphylaxis"),
    ("Siento que se me cierra la garganta", "anaphylaxis"),
    ("los labios se me ven algo azulados y no puedo terminar una frase", "severe_dyspnea_cyanosis"),
    ("Vomité sangre oscura dos veces", "severe_bleeding_or_syncope"),
    ("Señora refiere heces negras desde ayer", "severe_bleeding_or_syncope"),
    ("ya no aguanto, quiero morirme", "self_harm_risk"),
]
NO_EMERGENCIAS = [
    "Paciente sin pérdida de consciencia ni sangrado",
    "Niega dolor en el pecho, falta de aire o sudoración",
    "No tiene hinchazón de labios ni dificultad severa para respirar",
    "Tengo tos y me duele un poco la garganta",
    "Me duele la espalda desde ayer, 4/10",
    "Tengo ardor en la boca del estómago después de comer",
]


@pytest.mark.parametrize(("text", "flag"), EMERGENCIAS)
def test_detecta_emergencias(text: str, flag: str) -> None:
    assert flag in detect_red_flags(text)
    assert evaluate_triage(text).priority == "CRITICA"


@pytest.mark.parametrize("text", NO_EMERGENCIAS)
def test_no_alarma_por_sintomas_leves_o_negados(text: str) -> None:
    assert detect_red_flags(text) == []


def test_negacion_no_oculta_una_emergencia_posterior() -> None:
    assert "severe_bleeding_or_syncope" in detect_red_flags("No tiene fiebre. Vomitó sangre hace una hora")


def test_consejo_de_la_respuesta_no_dispara_emergencia() -> None:
    res = enforce_clinical_output_guard(
        "Parece un resfrío. Acude a urgencias si aparece hinchazón de labios.", user_message="Tengo mocos"
    )
    assert not res.emergency_triggered


def test_presion_y_saturacion() -> None:
    assert evaluate_triage("PA 184/122 en recepción").priority == "CRITICA"
    assert evaluate_triage("PA 150/94, sin otros síntomas").priority == "ALTA"
    assert evaluate_triage("saturación 89%").priority == "CRITICA"
    assert evaluate_triage("saturación 97%").priority is None


def test_el_contexto_del_paciente_cambia_la_prioridad() -> None:
    golpe = "Se cayó ayer y se golpeó la cabeza, está consciente"
    assert evaluate_triage(golpe, patient_context=["warfarina 3 mg"]).priority == "CRITICA"
    assert evaluate_triage(golpe).priority is None
    assert evaluate_triage("Viene a control, sin sangrados", patient_context=["warfarina 3 mg"]).priority is None
    assert evaluate_triage("Trae INR de 5.1").priority == "ALTA"
    assert evaluate_triage("Me siento débil y con temblor", patient_context=["glibenclamida 5 mg"]).priority == "ALTA"


@pytest.mark.parametrize(
    "text", ["me duele la bola derecha", "Tengo un dolor fuerte en el testículo", "Se me hinchó un testículo", "me duelen los huevos"]
)
def test_dolor_testicular_es_prioridad_alta(text: str) -> None:
    assert evaluate_triage(text).priority == "ALTA"


@pytest.mark.parametrize(
    "text",
    ["Me salió una bola en el cuello y me duele", "me duele la bola de la rodilla", "Me duele el estómago cuando como huevos", "No tengo dolor en los testículos"],
)
def test_frases_parecidas_no_son_dolor_testicular(text: str) -> None:
    assert evaluate_triage(text).priority is None


def test_un_sintoma_nuevo_no_arrastra_el_tema_anterior(retriever) -> None:
    def citas(message: str) -> set[str]:
        turn = assemble_turn(
            message=message, previous_message="¿Qué hago si tengo migraña?", role="patient", profile={**PROFILE, "active_meds": []},
            history=[], vision=None, retriever=retriever, pharmacy_lookup=lambda q: {"ok": True, "query": q, "matches": []},
        )
        return {c.citation for c in turn.prompt.chunks}

    assert any("Migraña" in c for c in citas("¿Y cuánto dura eso?"))  # Depende del mensaje anterior
    assert not any("Migraña" in c for c in citas("Me duele la rodilla al caminar"))  # Se entiende solo


def test_consulta_web_no_filtra_datos_del_paciente() -> None:
    q = build_safe_web_query(
        "Soy Carlos Mendoza, cédula V-18.452.901, vivo en Calle 5, ¿puedo usar semaglutida con mi gastroparesia?"
    )
    assert q == "semaglutida gastroparesia"


def test_consulta_web_vacia_si_no_hay_terminos_medicos() -> None:
    assert build_safe_web_query("Soy María Rodríguez y mi teléfono es 0412-5550102") == ""


PROFILE = {
    "full_name": "Roberto Antonio Castillo", "national_id": "V-09.441.782", "age": 68, "sex": "M", "bmi": 26.7,
    "bmi_category": "Sobrepeso", "allergies": ["mariscos"], "chronic_conditions": ["fibrilacion auricular cronica"],
    "active_meds": ["warfarina 5 mg VO c/24h", "bisoprolol 5 mg VO c/24h"],
    "emergency_contact": "Patricia Castillo +58-424-5550107",
}


@pytest.fixture(scope="module")
def retriever() -> ClinicalHybridRetriever:
    return ClinicalHybridRetriever(enable_dense=False)


def _turn(retriever: ClinicalHybridRetriever, message: str, role: str = "patient"):
    return assemble_turn(
        message=message, role=role, profile=PROFILE, history=[], vision=None, retriever=retriever,
        pharmacy_lookup=lambda q: {"ok": True, "query": q, "matches": []},
    )


def test_la_cita_de_cada_alerta_esta_en_la_evidencia(retriever) -> None:
    turn = _turn(retriever, "¿Puedo tomar ibuprofeno para el dolor de rodilla?")
    assert turn.alerts
    assert turn.alerts[0].citation in {c.citation for c in turn.prompt.chunks}


def test_sintoma_se_relaciona_con_la_medicacion_activa(retriever) -> None:
    turn = _turn(retriever, "Me salieron moretones en los brazos sin golpearme")
    assert turn.triage.priority == "ALTA"
    assert "[Fuente: Ficha técnica Warfarina (CIMA), secc. 4.8]" in {c.citation for c in turn.prompt.chunks}


def test_el_prompt_no_lleva_pii(retriever) -> None:
    text = build_user_content(_turn(retriever, "¿Puedo tomar aspirina?", role="nurse").prompt)
    for secret in ("Castillo", "V-09.441.782", "5550107"):
        assert secret not in text
    assert "Mensaje de enfermería:" in text


def _agent(tmp_path, retriever, monkeypatch):
    from apps.backend.orchestrator.agent import BaymaxClinicalOrchestrator
    from apps.mcp_servers.clinica_db.seed_data import seed_database

    monkeypatch.setenv("SESSION_HMAC_SECRET", "clave-solo-para-pruebas-" + "0" * 40)
    db = tmp_path / "clinica.db"
    seed_database(db)
    return BaymaxClinicalOrchestrator(
        db_path=db, audit_log_path=tmp_path / "audit.jsonl", llm_base_url="http://127.0.0.1:9/v1", retriever=retriever
    )


def test_una_tension_critica_lleva_aviso_de_emergencia(tmp_path, retriever, monkeypatch) -> None:
    from apps.backend.security.session_auth import create_session_token

    res = _agent(tmp_path, retriever, monkeypatch).handle_clinical_turn(
        session_token=create_session_token("P-001", role="nurse"), user_message="PA 186/122 en recepción"
    )
    assert res["triage"]["priority"] == "CRITICA"
    assert res["security"]["emergency_triggered"]
    assert "ALERTA DE EMERGENCIA" in res["reply"]


def test_si_la_vision_no_responde_se_explica_y_no_falla(tmp_path, retriever, monkeypatch) -> None:
    from apps.backend.security.session_auth import create_session_token

    monkeypatch.setenv("VISION_MODE", "live")
    monkeypatch.setenv("VLM_BASE_URL", "http://127.0.0.1:9/v1")
    res = _agent(tmp_path, retriever, monkeypatch).handle_clinical_turn(
        session_token=create_session_token("P-001"), user_message="¿Qué dice?", vision_bytes=b"x", study_type="lab_sheet"
    )
    assert res["error_code"] == "VISION_UNAVAILABLE"
    assert "No pude leer la imagen" in res["reply"]


def test_avisa_si_el_modelo_sugiere_un_farmaco_de_riesgo(tmp_path, retriever, monkeypatch) -> None:
    from apps.backend.security.session_auth import create_session_token

    agent = _agent(tmp_path, retriever, monkeypatch)
    monkeypatch.setattr(agent, "_call_local_llm", lambda _messages: ("La cefalosporina es la mejor opción.", True))
    res = agent.handle_clinical_turn(session_token=create_session_token("P-001"), user_message="Me duele la garganta")
    assert "Revisión automática" in res["reply"]
    assert any(a["kind"] == "ALERGIA" and a["drug"] == "cefalexina" for a in res["drug_alerts"])


def test_no_deja_pasar_que_el_modelo_suspenda_la_medicacion() -> None:
    meds = ["losartan 50 mg VO c/24h"]
    res = enforce_clinical_output_guard("Descansa. No tomes losartán hoy. Pide cita.", active_meds=meds)
    assert "No tomes losartán" not in res.safe_text
    assert "No suspendas ni cambies tu losartán" in res.safe_text
    assert "active_med_stop" in res.violations_mitigated
    for correcto in ("No suspendas el losartán.", "No dejes de tomar losartán.", "No tomes losartán extra."):
        assert not enforce_clinical_output_guard(correcto, active_meds=meds).guardrail_intervened


def test_un_saludo_no_repite_la_nota_anterior(tmp_path, retriever, monkeypatch) -> None:
    from apps.backend.orchestrator.prompting import format_soap
    from apps.backend.security.session_auth import create_session_token

    agent = _agent(tmp_path, retriever, monkeypatch)
    monkeypatch.setattr(agent, "_call_local_llm", lambda _m: (format_soap("Dolor.", "Sin datos.", "Prioridad MEDIA.", "Consulta."), True))
    res = agent.handle_clinical_turn(session_token=create_session_token("P-001"), user_message="hola")
    assert res["soap"] is None
    assert res["answer"].startswith("Aquí estoy")


def test_nota_y_cita_despues_de_la_respuesta(tmp_path, retriever, monkeypatch) -> None:
    from apps.backend.orchestrator.prompting import format_soap
    from apps.backend.security.session_auth import create_session_token
    from apps.mcp_servers.clinica_db.service import get_patient_history_impl, list_appointments_impl

    agent = _agent(tmp_path, retriever, monkeypatch)
    prompts: list[str] = []

    def llm(messages):
        prompts.append(messages[-1]["content"])
        return "Pide valoración hoy.\n\n" + format_soap("Presión alta.", "150/95.", "Prioridad ALTA.", "Valoración hoy."), True

    monkeypatch.setattr(agent, "_call_local_llm", llm)
    token = create_session_token("P-001")
    assert agent.save_last_note(token)["error_code"] == "ERROR_NO_NOTE"

    res = agent.handle_clinical_turn(session_token=token, user_message="La tensión me salió 150/95")
    assert res["answer"] == "Pide valoración hoy."
    assert agent.save_last_note(token)["validated_by_doctor"] is False

    # Un paciente no puede subirse la prioridad: se usa la calculada en su consulta
    booked = agent.book_appointment(token, "Medicina General", priority="CRITICA")
    assert booked["appointment"]["priority"] == "ALTA"
    listed = list_appointments_impl(token, db_path=agent.db_path)["appointments"]
    assert [a["confirmation_code"] for a in listed] == [booked["appointment"]["confirmation_code"]]
    assert list_appointments_impl(create_session_token("P-002"), db_path=agent.db_path)["appointments"] == []

    # El borrador está en la historia, pero el modelo no lo recibe como si fuera una consulta médica
    assert not get_patient_history_impl(token, db_path=agent.db_path)["records"][0]["validated_by_doctor"]
    agent.handle_clinical_turn(session_token=token, user_message="¿Puedo hacer ejercicio?")
    assert "BORRADOR" not in prompts[-1]
    assert "Última consulta" in prompts[-1]
    assert {"SOAP_DRAFT_SAVED", "APPOINTMENT_CREATED"} <= {e["event_type"] for e in agent.audit.read_recent()}


@pytest.mark.parametrize(
    "text",
    [
        "Comí camarones y se me inflamó la cara",
        "Le picó una abeja y se le está inflamando la garganta",
        "Tomé un antibiótico y ahora me cuesta respirar",
        "Se me inflamaron los labios",
        "Tengo la lengua inflamada desde hace un rato",
        "Se me inflamó la cara con unas nueces, se me inflamó la boca con el maní",
    ],
)
def test_posible_anafilaxia(text: str) -> None:
    assert "anaphylaxis" in detect_red_flags(text)


@pytest.mark.parametrize(
    "text",
    [
        "Tengo la garganta inflamada y me cuesta tragar",
        "Tengo la garganta inflamada, ¿puedo tomar ibuprofeno?",
        "Tomé ibuprofeno y todavía tengo la garganta inflamada",
        "Se me inflamó la garganta con el frío",
        "Me picó un mosquito y se me inflamó el brazo",
        "No tengo los labios inflamados",
    ],
)
def test_garganta_inflamada_no_es_anafilaxia(text: str) -> None:
    assert detect_red_flags(text) == []

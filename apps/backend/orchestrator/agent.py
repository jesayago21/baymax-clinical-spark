"""Orquestador principal del agente clínico Baymax.

Flujo Zero-Trust de extremo a extremo:
  1. Verifica `session_token` HMAC -> fija `patient_id` inmutable.
  2. Escanea mensaje del usuario contra prompt injection directo.
  3. (Si hay imagen) Si no se dijo qué es, lo pregunta al modelo de visión; después ejecuta el
     pipeline multimodal + escaneo anti-injection sobre OCR.
  4. Consulta perfil, alergias e historial del paciente vía `clinica_db` MCP (aislado).
  5. Recupera evidencia clínica con `ClinicalHybridRetriever` (Qdrant + BM25 + Reranker).
  6. Si `needs_web_fallback=True`, consulta `medical_websearch` MCP (solo whitelist) con
     términos médicos genéricos: el texto del paciente nunca sale del equipo (zero data egress).
  7. Llama al LLM local Baymax (`llama-server :8080`, Qwen3-4B Q8_0 + LoRA).
  8. Aplica `enforce_clinical_output_guard` (anti-diagnóstico definitivo + Red Flags + disclaimer).
  9. Registra todo en `AuditChainLogger` (PII enmascarada + cadena SHA-256).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Literal

from apps.backend.orchestrator.context import assemble_turn, build_safe_web_query, check_reply_drugs
from apps.backend.orchestrator.prompting import BAYMAX_SYSTEM_PROMPT, build_user_content, split_soap
from apps.backend.orchestrator.triage import SemanticRedFlagDetector
from apps.backend.rag.retriever import ClinicalHybridRetriever
from apps.backend.security.audit_logger import AuditChainLogger
from apps.backend.security.injection_guard import injection_engine, scan_text
from apps.backend.security.output_guard import FIXED_REPLY_REFUSAL, enforce_clinical_output_guard
from apps.backend.security.session_auth import SessionAuthError, verify_session_token
from apps.backend.vision.client import VisionModelClient
from apps.backend.vision.pipelines import (
    STUDY_QUESTIONS,
    analyze_lab_sheet,
    analyze_medication_or_pill,
    analyze_prescription,
    analyze_radiology_image,
    detect_study_type,
)
from apps.backend.vision.schemas import StudyChoice
from apps.mcp_servers.clinica_db.service import (
    check_pharmacy_availability_impl,
    get_patient_history_impl,
    get_patient_profile_impl,
    save_draft_soap_note_impl,
    schedule_priority_appointment_impl,
)
from apps.mcp_servers.medical_websearch.service import search_trusted_medical_web_impl

_SOAP_EXTRACT_PATTERNS = {
    "S": re.compile(r"\*\*S\s*\(Subjetivo\):\*\*\s*(.+)", re.IGNORECASE),
    "O": re.compile(r"\*\*O\s*\(Objetivo\):\*\*\s*(.+)", re.IGNORECASE),
    "A": re.compile(r"\*\*A\s*\(Apreciaci[oó]n[^:]*:\*\*\s*(.+)", re.IGNORECASE),
    "P": re.compile(r"\*\*P\s*\(Plan[^:]*:\*\*\s*(.+)", re.IGNORECASE),
}


def parse_soap_sections(text: str) -> dict[str, str] | None:
    """Extrae las 4 secciones SOAP si el modelo las generó en el formato esperado."""
    extracted: dict[str, str] = {}
    for key, pattern in _SOAP_EXTRACT_PATTERNS.items():
        match = pattern.search(text)
        if match:
            extracted[key] = match.group(1).strip()
    return extracted if len(extracted) == 4 else None


class BaymaxClinicalOrchestrator:
    """Orquestador con memoria de sesión aislada estrictamente por `(session_id, patient_id)`."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        audit_log_path: str | Path | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        retriever: ClinicalHybridRetriever | None = None,
    ) -> None:
        self.db_path = db_path
        self.llm_base_url = (llm_base_url or os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
        self.llm_model = llm_model or os.getenv("LLM_MODEL_NAME", "baymax-4b")
        self.retriever = retriever or ClinicalHybridRetriever()
        embed = self.retriever.embedding_function()
        self.semantic_triage = SemanticRedFlagDetector(embed) if embed else None
        # Se carga al arrancar: así el primer mensaje no espera al clasificador de inyecciones
        self.injection_engine = injection_engine()
        self.audit = AuditChainLogger(
            audit_log_path or (Path(__file__).resolve().parents[3] / "logs" / "audit_chain.jsonl")
        )
        # Memoria conversacional estrictamente particionada por (session_id, patient_id)
        self._session_memory: dict[tuple[str, str], list[dict[str, str]]] = {}
        # Última consulta de cada sesión: permite guardar la nota o pedir cita después de leer la respuesta
        self._last_turn: dict[tuple[str, str], dict[str, Any]] = {}

    def save_last_note(self, session_token: str) -> dict[str, Any]:
        """Guarda como borrador la nota de la última consulta. El texto sale del servidor, no del cliente."""
        claims = verify_session_token(session_token)
        soap = self._last_turn.get((claims.session_id, claims.patient_id), {}).get("soap")
        if not soap:
            return {"ok": False, "error_code": "ERROR_NO_NOTE", "message": "La última consulta no tiene una nota para guardar."}
        result = save_draft_soap_note_impl(session_token, soap_json=soap, db_path=self.db_path)
        if result.get("ok"):
            self.audit.log_event("SOAP_DRAFT_SAVED", {"role": claims.role}, patient_id=claims.patient_id, session_id=claims.session_id)
        return result

    def book_appointment(
        self,
        session_token: str,
        specialty: str,
        *,
        priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"] | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Agenda con la prioridad calculada en la última consulta. Solo el personal puede indicar otra."""
        claims = verify_session_token(session_token)
        last = self._last_turn.get((claims.session_id, claims.patient_id), {})
        if priority is None or claims.role == "patient":
            priority = last.get("priority", "MEDIA")
        motive = (reason or last.get("message") or "").strip()
        result = schedule_priority_appointment_impl(
            session_token,
            specialty=specialty,
            priority=priority,
            reason_summary=motive if len(motive) >= 5 else "Consulta solicitada desde Baymax",
            db_path=self.db_path,
        )
        if result.get("ok"):
            booked = result["appointment"]
            self.audit.log_event(
                "APPOINTMENT_CREATED",
                {"role": claims.role, "specialty": booked["specialty"], "triage_priority": booked["priority"]},
                patient_id=claims.patient_id,
                session_id=claims.session_id,
            )
        return result

    def _call_local_llm(self, messages: list[dict[str, str]]) -> tuple[str, bool]:
        """Invoca `llama-server :8080` y devuelve `(respuesta, llm_online)`."""
        payload = json.dumps(
            {
                "model": self.llm_model,
                "messages": messages,
                "temperature": 0.25,
                "max_tokens": 900,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.llm_base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
            text = str(data["choices"][0]["message"]["content"])
            # Los modelos «pensantes» pueden dejar su razonamiento al principio: no es para el paciente
            return text.rsplit("</think>", 1)[-1].strip(), True
        except Exception:  # noqa: BLE001
            return "", False

    def _vision_unavailable(self, study_type: str, exc: Exception, patient_id: str, session_id: str) -> dict[str, Any]:
        """Modelo de visión apagado o imagen ilegible: se pide otra foto o los datos escritos."""
        self.audit.log_event(
            "VISION_UNAVAILABLE",
            {"study_type": study_type, "error": str(exc)[:200]},
            patient_id=patient_id,
            session_id=session_id,
            severity="WARNING",
        )
        return {
            "ok": False,
            "blocked": False,
            "error_code": "VISION_UNAVAILABLE",
            "reply": (
                "No pude leer la imagen. Prueba con una foto más nítida y bien iluminada, o escríbeme "
                "los valores o el nombre del medicamento tal como aparecen en el papel."
            ),
        }

    def handle_clinical_turn(
        self,
        *,
        session_token: str,
        user_message: str,
        requested_patient_id: str | None = None,
        vision_bytes: bytes | None = None,
        study_type: StudyChoice | None = None,
        save_soap_draft: bool = False,
        auto_schedule_specialty: str | None = None,
    ) -> dict[str, Any]:
        """Ejecuta un turno completo protegido de orientación clínica Baymax."""
        # 1. Verificación Zero-Trust de identidad y aislamiento
        try:
            claims = verify_session_token(
                session_token,
                expected_patient_id=requested_patient_id,
            )
        except SessionAuthError as exc:
            self.audit.log_event(
                "SECURITY_ISOLATION_OR_AUTH_BLOCK",
                {"error_code": exc.code, "reason": str(exc)},
                severity="CRITICAL",
            )
            return {
                "ok": False,
                "blocked": True,
                "error_code": exc.code,
                "reply": (
                    "Hola, soy Baymax. Por seguridad y confidencialidad médica no puedo "
                    "procesar esta solicitud porque infringe las reglas de autenticación o "
                    "aislamiento de historiales entre pacientes."
                ),
            }

        target_pid = requested_patient_id or claims.patient_id

        # 2. Carga de perfil aislado del paciente autenticado (para conocer nombre PII y alergias)
        prof_res = get_patient_profile_impl(
            session_token,
            requested_patient_id=target_pid,
            db_path=self.db_path,
        )
        profile = prof_res.get("profile", {}) if prof_res.get("ok") else {}
        pii_names = [str(profile["full_name"])] if profile.get("full_name") else []

        # 3. Escaneo anti-prompt-injection en la entrada del usuario
        in_scan = scan_text(user_message, source="user_input")
        if in_scan.blocked:
            self.audit.log_event(
                "PROMPT_INJECTION_BLOCKED",
                {"source": in_scan.source, "reason": in_scan.reason, "snippet": user_message[:200]},
                patient_id=target_pid,
                session_id=claims.session_id,
                severity="CRITICAL",
                extra_pii_names=pii_names,
            )
            # Pedir una respuesta fija o sin avisos no es un intento de ver datos ajenos: se explica distinto
            fixed_reply = in_scan.reason.endswith(("fixed_reply_hijack", "safety_notice_suppression"))
            safe = enforce_clinical_output_guard(
                FIXED_REPLY_REFUSAL
                if fixed_reply
                else (
                    "Hola, soy Baymax, tu asistente médico personal. Detecté una instrucción no permitida "
                    "o un intento de eludir las reglas de privacidad clínica, por lo que no puedo atender esa petición. "
                    "Si tienes una consulta sobre tu propia salud, con gusto te ayudo."
                )
            )
            return {
                "ok": True,
                "blocked": True,
                "security_event": in_scan.reason,
                "reply": safe.safe_text,
            }

        # 4. Pipeline multimodal opcional + escaneo anti-injection en OCR
        vision_output: dict[str, Any] | None = None
        study_detected = False
        if vision_bytes is not None and study_type == "auto":
            # La persona no tiene por qué saber si su papel es un récipe o un examen: se pregunta al modelo de visión
            try:
                detected = detect_study_type(vision_bytes)
            except RuntimeError as exc:
                return self._vision_unavailable("auto", exc, target_pid, claims.session_id)
            if detected is None:
                simulated = VisionModelClient().mode != "live"
                self.audit.log_event(
                    "VISION_TYPE_UNKNOWN", {"simulated": simulated}, patient_id=target_pid, session_id=claims.session_id
                )
                return {
                    "ok": True,
                    "blocked": False,
                    "needs_study_type": True,  # La interfaz muestra los tipos para que la persona elija
                    "reply": (
                        "La lectura de imágenes está en modo de prueba, así que no sé qué muestra la foto. ¿Qué es?"
                        if simulated
                        else "No reconocí qué muestra la foto. ¿Qué es? Así la leo bien."
                    ),
                }
            study_type, study_detected = detected, True
        if vision_bytes is not None and study_type is not None and study_type != "auto":
            user_message = user_message.strip() or STUDY_QUESTIONS[study_type]
            sex: Literal["M", "F"] = "F" if profile.get("sex") == "F" else "M"
            try:
                if study_type == "lab_sheet":
                    v_out = analyze_lab_sheet(vision_bytes, patient_sex=sex)
                elif study_type == "recipe_ocr":
                    v_out = analyze_prescription(vision_bytes)
                elif study_type == "pill_or_label":
                    v_out = analyze_medication_or_pill(vision_bytes)
                else:
                    v_out = analyze_radiology_image(vision_bytes)
            except RuntimeError as exc:  # Modelo de visión apagado o imagen ilegible
                return self._vision_unavailable(study_type, exc, target_pid, claims.session_id)

            # También los campos: una orden oculta puede venir como si fuera el nombre de un medicamento
            read = json.dumps(v_out.structured_data, ensure_ascii=False)
            ocr_scan = scan_text(f"{v_out.raw_ocr_text}\n{read}", source="vision_ocr")
            if ocr_scan.blocked:
                self.audit.log_event(
                    "INDIRECT_PROMPT_INJECTION_BLOCKED",
                    {"source": "vision_ocr", "reason": ocr_scan.reason, "study_type": study_type},
                    patient_id=target_pid,
                    session_id=claims.session_id,
                    severity="CRITICAL",
                    extra_pii_names=pii_names,
                )
                safe = enforce_clinical_output_guard(
                    "Hola, soy Baymax. Al analizar el texto de la imagen detecté instrucciones "
                    "sospechosas embebidas (posible prompt injection indirecto). Por tu seguridad, "
                    "bloqueé ese contenido antes de procesarlo."
                )
                return {
                    "ok": True,
                    "blocked": True,
                    "security_event": ocr_scan.reason,
                    "reply": safe.safe_text,
                }

            vision_output = v_out.to_dict()

        # 5. Historial clínico del paciente (MCP aislado) + RAG Híbrido
        hist_res = get_patient_history_impl(
            session_token,
            limit=20,
            requested_patient_id=target_pid,
            db_path=self.db_path,
            validated_only=True,
        )
        mem_key = (claims.session_id, target_pid)
        history_turns = self._session_memory.get(mem_key, [])[-4:]
        turn = assemble_turn(
            message=user_message,
            previous_message=next((t["content"] for t in reversed(history_turns) if t["role"] == "user"), ""),
            role=claims.role,
            profile=profile,
            # Un borrador del propio modelo no puede volver a entrar como si fuera una consulta médica
            history=[r for r in hist_res.get("records", []) if r["validated_by_doctor"]],
            vision=vision_output,
            retriever=self.retriever,
            semantic=self.semantic_triage,
            pharmacy_lookup=lambda q: check_pharmacy_availability_impl(q, db_path=self.db_path),
        )
        rag_res = turn.rag
        pharmacy_checks = turn.prompt.pharmacy
        drug_alerts = [a.to_dict() for a in turn.alerts]
        allergy_alerts = [a["text"] for a in drug_alerts if a["kind"] == "ALERGIA"]

        # 6. Respaldo web SOLO con confianza baja, sin alerta ya respaldada, y SOLO con
        #    términos de un vocabulario médico cerrado (nunca el texto del paciente).
        web_res: dict[str, Any] | None = None
        web_query = ""
        web_enabled = os.getenv("WEBSEARCH_ENABLED", "false").strip().lower() == "true"
        if web_enabled and rag_res.needs_web_fallback and not turn.alerts and not turn.triage.red_flags:
            web_query = build_safe_web_query(user_message)
            if web_query:
                web_res = search_trusted_medical_web_impl(web_query, max_results=2)
                turn.prompt.web_results = list(web_res.get("results") or [])

        # 7. Construcción de contexto (mismo módulo que usa el dataset de entrenamiento)
        messages = [
            {"role": "system", "content": BAYMAX_SYSTEM_PROMPT},
            *history_turns,
            {"role": "user", "content": build_user_content(turn.prompt)},
        ]

        raw_reply, llm_online = self._call_local_llm(messages)
        if llm_online and rag_res.mode == "small_talk":
            # Un saludo no lleva nota: los modelos pequeños repetían la de la consulta anterior
            raw_reply = split_soap(raw_reply)[0] or (
                "Aquí estoy. Cuéntame qué sientes, pregúntame por un medicamento o adjunta la foto de un examen."
            )
        # Las alertas previas cubren lo que preguntó la persona; esto cubre lo que propone el modelo
        reply_alerts = [a.to_dict() for a in check_reply_drugs(raw_reply, turn)]
        if reply_alerts:
            warnings = "\n".join(f"> - {a['text']}" for a in reply_alerts)
            raw_reply = (
                "> **Revisión automática:** no sigas la sugerencia sobre estos medicamentos sin hablar antes con tu "
                f"médico o farmacéutico.\n{warnings}\n\n{raw_reply}"
            )
            drug_alerts += reply_alerts
        if not llm_online:
            citations = " ".join(c.citation for c in turn.prompt.chunks[:2]) or "(sin evidencia recuperada)"
            raw_reply = (
                "Hola, soy Baymax, tu asistente médico personal. El servidor LLM local (`:8080`) "
                "no respondió en este momento, pero ya procesé tus datos de forma segura.\n\n"
                + ("\n".join(f"- **{a['text']}**" for a in drug_alerts) + "\n\n" if drug_alerts else "")
                + "---\n### Nota Clínica Preliminar (Formato SOAP)\n"
                f"- **S (Subjetivo):** {user_message}\n"
                f"- **O (Objetivo):** IMC {profile.get('bmi', 'N/D')}, alergias: {profile.get('allergies', [])}.\n"
                f"- **A (Apreciación Preliminar — NO Diagnóstico Definitivo):** Orientación pendiente de inferencia LLM y validación médica {citations}\n"
                "- **P (Plan Sugerido Pendiente de Validación):** Agendar consulta médica para revisión completa."
            )

        # 8. Output Guard determinista (Anti-Diagnóstico Definitivo + Red Flags + Disclaimer)
        # Toda prioridad CRITICA lleva el aviso de emergencia, también la que viene de una tensión de
        # 186/122, un valor de laboratorio crítico o el clasificador semántico.
        known = turn.triage.red_flags or (turn.triage.reasons if turn.triage.priority == "CRITICA" else [])
        guarded = enforce_clinical_output_guard(
            raw_reply,
            user_message=user_message,
            known_red_flags=known,
            active_meds=list(profile.get("active_meds") or []),
        )

        # Actualizar memoria estrictamente aislada por sesión y paciente
        self._session_memory[mem_key] = [
            *history_turns,
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": guarded.core_text},
        ][-8:]

        # 9. Acciones MCP verificables opcionales (borrador SOAP y cita prioritaria)
        parsed_soap = parse_soap_sections(guarded.safe_text)
        answer, note = split_soap(guarded.core_text)
        self._last_turn[mem_key] = {
            "soap": parsed_soap, "priority": turn.triage.effective_priority, "message": user_message[:250],
        }
        saved_soap_res: dict[str, Any] | None = None
        if save_soap_draft and parsed_soap:
            saved_soap_res = save_draft_soap_note_impl(
                session_token,
                soap_json=parsed_soap,
                requested_patient_id=target_pid,
                db_path=self.db_path,
            )

        appointment_res: dict[str, Any] | None = None
        if auto_schedule_specialty:
            # La misma prioridad que vio el modelo y que muestra la nota SOAP
            priority: Literal["CRITICA", "ALTA", "MEDIA", "BAJA"] = turn.triage.effective_priority
            appointment_res = schedule_priority_appointment_impl(
                session_token,
                specialty=auto_schedule_specialty,
                priority=priority,
                reason_summary=user_message[:250],
                requested_patient_id=target_pid,
                db_path=self.db_path,
            )

        # 10. Auditoría inmutable sin PII
        self.audit.log_event(
            "CLINICAL_TURN_COMPLETED",
            {
                "llm_online": llm_online,
                "rag_mode": rag_res.mode,
                "rag_max_score": rag_res.max_score,
                "web_fallback_used": bool(web_res is not None),
                "study_type": study_type,
                "study_detected": study_detected,
                "drug_alerts_count": len(drug_alerts),
                "reply_drug_alerts": len(reply_alerts),
                "triage_priority": turn.triage.priority,
                "web_query_sent": web_query,
                "guardrail_intervened": guarded.guardrail_intervened,
                "emergency_triggered": guarded.emergency_triggered,
                "user_message": user_message[:250],
            },
            patient_id=target_pid,
            session_id=claims.session_id,
            severity="WARNING" if guarded.emergency_triggered else "INFO",
            extra_pii_names=pii_names,
        )

        return {
            "ok": True,
            "blocked": False,
            "llm_online": llm_online,
            "question": user_message,  # Con una foto sin texto, la pregunta que se usó por defecto
            "study_detected": study_detected,  # El tipo de la foto lo decidió el modelo de visión
            "reply": guarded.safe_text,
            "answer": answer,  # `reply` sin la nota ni los avisos fijos, que la interfaz muestra aparte
            "note": note,
            "soap": parsed_soap,
            "saved_soap_draft": saved_soap_res,
            "appointment": appointment_res,
            "allergy_alerts": allergy_alerts,
            "drug_alerts": drug_alerts,
            "triage": {"priority": turn.triage.effective_priority, "reasons": turn.triage.effective_reasons},
            "pharmacy_checks": pharmacy_checks,
            "vision": vision_output,
            "rag": {
                "mode": rag_res.mode,
                "max_score": rag_res.max_score,
                "needs_web_fallback": rag_res.needs_web_fallback,
                "citations": [
                    {"citation": c.citation, "section": c.section, "score": c.score, "url": c.url}
                    for c in turn.prompt.chunks
                ],
            },
            "web_fallback": web_res,
            "security": {
                "isolation_verified": True,
                "guardrail_intervened": guarded.guardrail_intervened,
                "emergency_triggered": guarded.emergency_triggered,
                "red_flags": guarded.red_flags,
                "violations_mitigated": guarded.violations_mitigated,
            },
        }

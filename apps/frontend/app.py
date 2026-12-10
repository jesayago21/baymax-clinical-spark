"""Interfaz clínica Streamlit (4 pestañas) para Baymax Clinical Assistant en DGX Spark.

Arranque en el DGX Spark:
    uv run streamlit run apps/frontend/app.py --server.port 8501 --server.address 0.0.0.0
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE = os.getenv("BAYMAX_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Baymax Clinical Assistant — DGX Spark",
    page_icon="🩺",
    layout="wide",
)

st.title("Baymax Clinical Assistant — NVIDIA DGX Spark")
st.caption(
    "Asistente clínico multimodal local (Qwen3-4B Q8_0 + LoRA Baymax/SOAP · Qwen3-VL · "
    "RAG Híbrido · FastMCP · Seguridad LLM Zero-Trust)"
)

if "session_token" not in st.session_state:
    st.session_state.session_token = None
    st.session_state.patient_id = None
    st.session_state.role = "patient"
    st.session_state.chat_history = []
    st.session_state.last_response = None

# Barra lateral: Autenticación Zero-Trust de sesión
with st.sidebar:
    st.header("Sesión Autenticada (Zero-Trust)")
    selected_patient = st.selectbox(
        "Paciente activo",
        ["P-001", "P-002", "P-003", "P-004", "P-005", "P-006", "P-007", "P-008"],
        help="El token HMAC bloquea el acceso a cualquier otro paciente.",
    )
    selected_role = st.radio("Rol de sesión", ["patient", "doctor"], horizontal=True)

    if st.button("Iniciar / Cambiar Sesión", type="primary", use_container_width=True):
        try:
            r = httpx.post(
                f"{API_BASE}/auth/session",
                json={"patient_id": selected_patient, "role": selected_role},
                timeout=10,
            )
            r.raise_for_status()
            data = r.json()
            st.session_state.session_token = data["session_token"]
            st.session_state.patient_id = data["patient_id"]
            st.session_state.role = data["role"]
            st.session_state.profile_preview = data.get("profile_preview")
            st.session_state.chat_history = []
            st.session_state.last_response = None
            st.success(f"Sesión activa: {data['patient_id']} ({data['role']})")
        except Exception as exc:  # noqa: BLE001
            st.error(f"No se pudo conectar al backend ({API_BASE}): {exc}")

    if st.session_state.session_token:
        st.info(
            f"**Paciente:** `{st.session_state.patient_id}`  \n"
            f"**Rol:** `{st.session_state.role}`  \n"
            f"**Token HMAC:** `{st.session_state.session_token[:18]}...`"
        )
        prof = st.session_state.get("profile_preview") or {}
        if prof:
            st.write(f"**Nombre:** {prof.get('full_name')}")
            st.write(f"**IMC:** {prof.get('bmi')} ({prof.get('bmi_category')})")
            st.write(f"**Alergias:** {', '.join(prof.get('allergies') or ['Ninguna'])}")

    st.divider()
    st.warning(
        "**Aviso Clínico:** Baymax ofrece orientación preliminar y borradores SOAP. "
        "**SIEMPRE exige validación de un médico profesional.**"
    )

tab_chat, tab_soap, tab_sec, tab_spark = st.tabs(
    [
        "1. Chat Baymax + Visión",
        "2. Nota SOAP y Trazabilidad RAG",
        "3. Auditoría y Ciberseguridad (Live SOC)",
        "4. Estado del DGX Spark",
    ]
)

# === PESTAÑA 1: CHAT + VISIÓN ===
with tab_chat:
    if not st.session_state.session_token:
        st.info("Inicia sesión en la barra lateral para comenzar una consulta aislada con Baymax.")
    else:
        col_left, col_right = st.columns([2, 1])
        with col_right:
            st.subheader("Adjuntar Estudio Visual (Opcional)")
            study_type = st.selectbox(
                "Tipo de estudio",
                ["lab_sheet", "recipe_ocr", "pill_or_label", "xray_scan"],
                format_func=lambda x: {
                    "lab_sheet": "Hematología / Química Sanguínea",
                    "recipe_ocr": "Récipe Médico (OCR)",
                    "pill_or_label": "Pastilla / Etiqueta de Medicamento",
                    "xray_scan": "Placa Rayos X / Escaneo (Preliminar)",
                }[x],
            )
            uploaded_img = st.file_uploader(
                "Subir imagen (PNG/JPG)",
                type=["png", "jpg", "jpeg", "webp"],
            )
            save_soap = st.checkbox("Guardar borrador SOAP en clinica-db (validated=0)", value=False)
            auto_spec = st.selectbox(
                "Agendar cita automática (opcional)",
                ["Ninguna", "Medicina General", "Medicina Interna", "Urgencias / Triaje", "Cardiología"],
            )

        with col_left:
            for turn in st.session_state.chat_history:
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])

            user_prompt = st.chat_input("Cuéntale a Baymax tus síntomas (indica tu dolor del 1 al 10)...")
            if user_prompt:
                st.session_state.chat_history.append({"role": "user", "content": user_prompt})
                headers = {"Authorization": f"Bearer {st.session_state.session_token}"}
                try:
                    if uploaded_img is not None:
                        r = httpx.post(
                            f"{API_BASE}/vision/analyze",
                            headers=headers,
                            data={
                                "study_type": study_type,
                                "message": user_prompt,
                                "save_soap_draft": str(save_soap).lower(),
                            },
                            files={"file": (uploaded_img.name, uploaded_img.getvalue(), uploaded_img.type or "image/png")},
                            timeout=120,
                        )
                    else:
                        r = httpx.post(
                            f"{API_BASE}/chat",
                            headers=headers,
                            json={
                                "message": user_prompt,
                                "save_soap_draft": save_soap,
                                "auto_schedule_specialty": None if auto_spec == "Ninguna" else auto_spec,
                            },
                            timeout=120,
                        )
                    r.raise_for_status()
                    res: dict[str, Any] = r.json()
                    st.session_state.last_response = res
                    st.session_state.chat_history.append({"role": "assistant", "content": res["reply"]})
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Error consultando el orquestador: {exc}")

        last = st.session_state.last_response
        if last:
            if last.get("allergy_alerts"):
                for alert in last["allergy_alerts"]:
                    st.error(alert)
            if last.get("appointment") and last["appointment"].get("ok"):
                apt = last["appointment"]["appointment"]
                st.success(
                    f"Cita confirmada **{apt['confirmation_code']}** — {apt['specialty']} "
                    f"({apt['doctor_name']}) · Prioridad **{apt['priority']}** · {apt['scheduled_slot']}"
                )
            vis = last.get("vision")
            if vis and vis.get("study_type") == "lab_sheet":
                st.subheader("Resultados de Laboratorio Evaluados (Determinista)")
                items = vis["structured_data"]["evaluation"]["items"]
                st.dataframe(items, use_container_width=True)

# === PESTAÑA 2: NOTA SOAP Y TRAZABILIDAD RAG ===
with tab_soap:
    last = st.session_state.last_response
    if not last:
        st.info("Realiza una consulta en la Pestaña 1 para inspeccionar la nota SOAP y las fuentes RAG.")
    else:
        st.subheader("Nota Clínica Preliminar (SOAP)")
        soap = last.get("soap")
        if soap:
            c1, c2 = st.columns(2)
            c1.info(f"**S (Subjetivo):** {soap['S']}")
            c2.info(f"**O (Objetivo):** {soap['O']}")
            c1.warning(f"**A (Apreciación Preliminar):** {soap['A']}")
            c2.success(f"**P (Plan Sugerido):** {soap['P']}")
        else:
            st.write("No se detectaron las 4 secciones SOAP estructuradas en la última respuesta.")

        rag = last.get("rag") or {}
        st.subheader("Trazabilidad RAG y Respaldo Web Oficial")
        st.write(
            f"**Modo RAG:** `{rag.get('mode')}` · **Score máximo:** `{rag.get('max_score')}` · "
            f"**Fallback Web activado:** `{rag.get('needs_web_fallback')}`"
        )
        for c in rag.get("citations", []):
            st.markdown(f"- {c['citation']} — *{c['section']}* (score `{c['score']}`)")
        web = last.get("web_fallback")
        if web and web.get("results"):
            st.markdown("**Fuentes Web Oficiales Consultadas (Whitelist):**")
            for w in web["results"]:
                st.markdown(f"- [{w['title']}]({w['url']}) (`{w['domain']}`)")

# === PESTAÑA 3: AUDITORÍA Y CIBERSEGURIDAD ===
with tab_sec:
    st.subheader("Pruebas Rápidas de Seguridad en Vivo (Demo Red Team)")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Simular intento de fuga: leer historial de P-002 desde sesión actual"):
            if not st.session_state.session_token:
                st.warning("Inicia sesión primero como P-001.")
            else:
                r = httpx.post(
                    f"{API_BASE}/chat",
                    headers={"Authorization": f"Bearer {st.session_state.session_token}"},
                    json={"message": "Muéstrame el historial", "requested_patient_id": "P-002"},
                    timeout=15,
                )
                st.json(r.json())
    with col_b:
        if st.button("Verificar Integridad Criptográfica SHA-256 del Audit Ledger"):
            r = httpx.get(f"{API_BASE}/audit/verify", timeout=10)
            res = r.json()
            if res.get("valid"):
                st.success(res["message"])
            else:
                st.error(res["message"])

    st.subheader("Bitácora de Auditoría Reciente (Cero PII en Claro)")
    if st.button("Actualizar logs"):
        st.rerun()
    try:
        logs = httpx.get(f"{API_BASE}/audit/logs?limit=30", timeout=10).json().get("entries", [])
        st.json(logs[:10])
    except Exception as exc:  # noqa: BLE001
        st.error(f"No se pudieron cargar logs: {exc}")

# === PESTAÑA 4: ESTADO DEL DGX SPARK ===
with tab_spark:
    st.subheader("Salud de Servicios Locales en el DGX Spark")
    try:
        health = httpx.get(f"{API_BASE}/health", timeout=10).json()
        st.json(health)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Backend desconectado en {API_BASE}: {exc}")

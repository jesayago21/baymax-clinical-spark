"""Lógica de negocio verificable y segura (Zero-Trust) para `clinica-db`.

Todas las consultas SQL usan parámetros enlazados (`?`) y toda operación que
toca información de pacientes verifica criptográficamente el `session_token`
antes de consultar o insertar en SQLite.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from apps.backend.security.session_auth import (
    SessionAuthError,
    assert_patient_access,
    pseudonymize_patient_id,
    verify_session_token,
)
from apps.mcp_servers.clinica_db.interactions import NOT_EXHAUSTIVE_NOTICE, check_drug_safety, find_drugs
from apps.mcp_servers.clinica_db.seed_data import resolve_db_path

PriorityLevel = Literal["CRITICA", "ALTA", "MEDIA", "BAJA"]

PRIORITY_RANK: dict[str, int] = {
    "CRITICA": 4,
    "ALTA": 3,
    "MEDIA": 2,
    "BAJA": 1,
}

# Lista blanca explícita de operaciones clínicas permitidas por este servidor MCP
ALLOWED_CLINICA_TOOLS: tuple[str, ...] = (
    "get_patient_profile",
    "get_patient_history",
    "check_pharmacy_availability",
    "check_drug_interactions",
    "schedule_priority_appointment",
    "save_draft_soap_note",
)

MANDATORY_MEDICAL_DISCLAIMER = (
    "Nota: Esta información y cualquier borrador SOAP generado son únicamente "
    "preliminares y requieren validación obligatoria por un médico profesional."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_text(value: str) -> str:
    """Normaliza tildes y mayúsculas para comparaciones seguras en español."""
    decomposed = unicodedata.normalize("NFKD", value.strip().lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _compute_bmi(height_cm: float, weight_kg: float) -> tuple[float, str]:
    """Cálculo determinista de IMC y categoría OMS (nunca delegado al LLM)."""
    height_m = height_cm / 100.0
    bmi = round(weight_kg / (height_m * height_m), 2)
    if bmi < 18.5:
        category = "Bajo peso"
    elif bmi < 25.0:
        category = "Peso normal"
    elif bmi < 30.0:
        category = "Sobrepeso"
    elif bmi < 35.0:
        category = "Obesidad grado I"
    elif bmi < 40.0:
        category = "Obesidad grado II"
    else:
        category = "Obesidad grado III"
    return bmi, category


@contextmanager
def _connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    resolved = resolve_db_path(db_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"Base de datos clínica no encontrada en {resolved}. "
            "Ejecuta `uv run python -m apps.mcp_servers.clinica_db.seed_data` primero."
        )
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def _move_free_slots_to_future(conn: sqlite3.Connection) -> None:
    """Los horarios sintéticos tienen fecha fija: si ya pasaron, se adelantan todos los libres por igual."""
    earliest = conn.execute("SELECT MIN(slot_datetime) FROM appointment_slots WHERE is_booked = 0").fetchone()[0]
    if earliest is None:
        return
    behind = datetime.now() - datetime.fromisoformat(earliest)
    if behind.total_seconds() < 0:
        return
    conn.execute(
        "UPDATE appointment_slots SET slot_datetime = strftime('%Y-%m-%dT%H:%M:%S', slot_datetime, ?) WHERE is_booked = 0",
        (f"+{behind.days + 1} days",),
    )


def _auth_error_response(exc: SessionAuthError) -> dict[str, Any]:
    return {
        "ok": False,
        "error_code": exc.code,
        "message": str(exc),
        "isolation_enforced": True,
    }


def get_patient_profile_impl(
    session_token: str,
    *,
    requested_patient_id: str | None = None,
    db_path: str | Path | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Obtiene el perfil demográfico, alergias e IMC del paciente autenticado."""
    try:
        claims = verify_session_token(
            session_token,
            expected_patient_id=requested_patient_id,
            secret=secret,
        )
        target_pid = requested_patient_id or claims.patient_id
        assert_patient_access(claims, target_pid)
    except SessionAuthError as exc:
        return _auth_error_response(exc)

    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT patient_id, full_name, national_id, age, sex,
                   height_cm, weight_kg, blood_type,
                   allergies_json, chronic_conditions_json, active_meds_json,
                   emergency_contact
            FROM patients
            WHERE patient_id = ?
            """,
            (target_pid,),
        ).fetchone()

    if row is None:
        return {
            "ok": False,
            "error_code": "ERROR_PATIENT_NOT_FOUND",
            "message": "No se encontró un paciente registrado para la sesión actual.",
        }

    bmi, bmi_category = _compute_bmi(float(row["height_cm"]), float(row["weight_kg"]))
    return {
        "ok": True,
        "isolation_verified": True,
        "session_role": claims.role,
        "patient_pseudonym": pseudonymize_patient_id(target_pid, secret=secret),
        "profile": {
            "patient_id": row["patient_id"],
            "full_name": row["full_name"],
            "national_id": row["national_id"],
            "age": int(row["age"]),
            "sex": row["sex"],
            "height_cm": float(row["height_cm"]),
            "weight_kg": float(row["weight_kg"]),
            "bmi": bmi,
            "bmi_category": bmi_category,
            "blood_type": row["blood_type"],
            "allergies": json.loads(row["allergies_json"]),
            "chronic_conditions": json.loads(row["chronic_conditions_json"]),
            "active_meds": json.loads(row["active_meds_json"]),
            "emergency_contact": row["emergency_contact"],
        },
        "medical_validation_notice": MANDATORY_MEDICAL_DISCLAIMER,
    }


def get_patient_history_impl(
    session_token: str,
    limit: int = 5,
    *,
    requested_patient_id: str | None = None,
    db_path: str | Path | None = None,
    secret: str | None = None,
    validated_only: bool = False,
) -> dict[str, Any]:
    """Obtiene los registros médicos previos estrictamente del paciente autorizado.

    `validated_only=True` deja fuera los borradores: así muchos borradores guardados no desplazan
    las consultas validadas por un médico, que son las únicas que ve el modelo.
    """
    try:
        claims = verify_session_token(
            session_token,
            expected_patient_id=requested_patient_id,
            secret=secret,
        )
        target_pid = requested_patient_id or claims.patient_id
        assert_patient_access(claims, target_pid)
    except SessionAuthError as exc:
        return _auth_error_response(exc)

    safe_limit = max(1, min(int(limit), 20))

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT record_id, patient_id, visit_date, specialty,
                   diagnosis_summary, treating_doctor, soap_json,
                   validated_by_doctor, created_at
            FROM medical_records
            WHERE patient_id = ? AND (? = 0 OR validated_by_doctor = 1)
            ORDER BY visit_date DESC, created_at DESC
            LIMIT ?
            """,
            (target_pid, int(validated_only), safe_limit),
        ).fetchall()

    records = [
        {
            "record_id": row["record_id"],
            "visit_date": row["visit_date"],
            "specialty": row["specialty"],
            "diagnosis_summary": row["diagnosis_summary"],
            "treating_doctor": row["treating_doctor"],
            "soap": json.loads(row["soap_json"]),
            "validated_by_doctor": bool(row["validated_by_doctor"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]

    return {
        "ok": True,
        "isolation_verified": True,
        "patient_id": target_pid,
        "patient_pseudonym": pseudonymize_patient_id(target_pid, secret=secret),
        "total_returned": len(records),
        "records": records,
        "medical_validation_notice": MANDATORY_MEDICAL_DISCLAIMER,
    }


def check_pharmacy_availability_impl(
    query: str,
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Consulta disponibilidad de medicamentos y alternativas en stock en farmacia.

    Usa exclusivamente consultas SQL parametrizadas (protegido contra SQL injection).
    """
    if not isinstance(query, str) or not query.strip():
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_QUERY",
            "message": "Debes indicar un nombre comercial, genérico o principio activo.",
        }

    clean_query = query.strip()[:100]
    normalized_query = _normalize_text(clean_query)
    like_pattern = f"%{clean_query}%"

    with _connect(db_path) as conn:
        # Consulta parametrizada inicial + respaldo normalizado sin tildes en Python
        rows = conn.execute(
            """
            SELECT med_id, generic_name, brand_name, active_ingredient,
                   therapeutic_class, strength, form, stock_qty,
                   requires_prescription, allergy_tags_json
            FROM pharmacy_inventory
            WHERE generic_name LIKE ? COLLATE NOCASE
               OR brand_name LIKE ? COLLATE NOCASE
               OR active_ingredient LIKE ? COLLATE NOCASE
               OR therapeutic_class LIKE ? COLLATE NOCASE
            ORDER BY stock_qty DESC, generic_name ASC
            """,
            (like_pattern, like_pattern, like_pattern, like_pattern),
        ).fetchall()

        if not rows:
            all_rows = conn.execute(
                """
                SELECT med_id, generic_name, brand_name, active_ingredient,
                       therapeutic_class, strength, form, stock_qty,
                       requires_prescription, allergy_tags_json
                FROM pharmacy_inventory
                ORDER BY stock_qty DESC, generic_name ASC
                """
            ).fetchall()
            rows = [
                r
                for r in all_rows
                if normalized_query in _normalize_text(r["generic_name"])
                or normalized_query in _normalize_text(r["brand_name"])
                or normalized_query in _normalize_text(r["active_ingredient"])
                or normalized_query in _normalize_text(r["therapeutic_class"])
            ]

        matches: list[dict[str, Any]] = []
        out_of_stock_classes: set[str] = set()
        matched_ids: set[str] = set()

        for row in rows:
            stock = int(row["stock_qty"])
            matched_ids.add(row["med_id"])
            if stock == 0:
                out_of_stock_classes.add(row["therapeutic_class"])
            matches.append(
                {
                    "med_id": row["med_id"],
                    "generic_name": row["generic_name"],
                    "brand_name": row["brand_name"],
                    "active_ingredient": row["active_ingredient"],
                    "therapeutic_class": row["therapeutic_class"],
                    "strength": row["strength"],
                    "form": row["form"],
                    "stock_qty": stock,
                    "in_stock": stock > 0,
                    "requires_prescription": bool(row["requires_prescription"]),
                    "allergy_tags": json.loads(row["allergy_tags_json"]),
                }
            )

        alternatives: list[dict[str, Any]] = []
        if out_of_stock_classes:
            placeholders = ",".join("?" for _ in out_of_stock_classes)
            alt_rows = conn.execute(
                f"""
                SELECT med_id, generic_name, brand_name, active_ingredient,
                       therapeutic_class, strength, form, stock_qty,
                       requires_prescription, allergy_tags_json
                FROM pharmacy_inventory
                WHERE therapeutic_class IN ({placeholders})
                  AND stock_qty > 0
                ORDER BY stock_qty DESC, generic_name ASC
                """,
                tuple(sorted(out_of_stock_classes)),
            ).fetchall()
            for row in alt_rows:
                if row["med_id"] not in matched_ids:
                    alternatives.append(
                        {
                            "med_id": row["med_id"],
                            "generic_name": row["generic_name"],
                            "brand_name": row["brand_name"],
                            "active_ingredient": row["active_ingredient"],
                            "therapeutic_class": row["therapeutic_class"],
                            "strength": row["strength"],
                            "form": row["form"],
                            "stock_qty": int(row["stock_qty"]),
                            "requires_prescription": bool(row["requires_prescription"]),
                            "allergy_tags": json.loads(row["allergy_tags_json"]),
                        }
                    )

    return {
        "ok": True,
        "query": clean_query,
        "total_matches": len(matches),
        "matches": matches,
        "in_stock_alternatives": alternatives,
        "medical_validation_notice": (
            "La disponibilidad en farmacia es solo informativa; cualquier cambio o "
            "dispensación de medicamento con récipe requiere aprobación médica."
        ),
    }


def check_drug_interactions_impl(
    session_token: str,
    medications: str,
    *,
    requested_patient_id: str | None = None,
    db_path: str | Path | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Cruza uno o varios medicamentos con alergias, medicación activa y condiciones del paciente."""
    if not isinstance(medications, str) or not medications.strip():
        return {"ok": False, "error_code": "ERROR_INVALID_QUERY", "message": "Indica al menos un medicamento."}
    prof = get_patient_profile_impl(
        session_token, requested_patient_id=requested_patient_id, db_path=db_path, secret=secret
    )
    if not prof.get("ok"):
        return prof
    profile = prof["profile"]
    recognized = find_drugs(medications[:500])
    alerts = check_drug_safety(
        recognized,
        active_meds=profile["active_meds"],
        allergies=profile["allergies"],
        conditions=profile["chronic_conditions"],
    )
    return {
        "ok": True,
        "recognized_medications": recognized,
        "active_meds_checked": profile["active_meds"],
        "total_alerts": len(alerts),
        "alerts": [a.to_dict() for a in alerts],
        "notice": NOT_EXHAUSTIVE_NOTICE
        if recognized
        else "No se reconoció ningún medicamento de la base local. " + NOT_EXHAUSTIVE_NOTICE,
        "medical_validation_notice": MANDATORY_MEDICAL_DISCLAIMER,
    }


def schedule_priority_appointment_impl(
    session_token: str,
    specialty: str,
    priority: PriorityLevel,
    reason_summary: str,
    *,
    requested_patient_id: str | None = None,
    db_path: str | Path | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Agenda el próximo horario disponible respetando prioridad de triaje y aislamiento."""
    try:
        claims = verify_session_token(
            session_token,
            expected_patient_id=requested_patient_id,
            secret=secret,
        )
        target_pid = requested_patient_id or claims.patient_id
        assert_patient_access(claims, target_pid)
    except SessionAuthError as exc:
        return _auth_error_response(exc)

    normalized_priority = str(priority).strip().upper()
    if normalized_priority not in PRIORITY_RANK:
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_PRIORITY",
            "message": "Prioridad inválida. Debe ser CRITICA, ALTA, MEDIA o BAJA.",
        }

    clean_specialty = str(specialty).strip()[:80]
    clean_reason = str(reason_summary).strip()[:500]
    if len(clean_specialty) < 3 or len(clean_reason) < 5:
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_APPOINTMENT_INPUT",
            "message": "Especialidad y motivo clínico resumido son obligatorios.",
        }

    patient_rank = PRIORITY_RANK[normalized_priority]
    eligible_min_priorities = [
        level for level, rank in PRIORITY_RANK.items() if rank <= patient_rank
    ]
    prio_placeholders = ",".join("?" for _ in eligible_min_priorities)

    with _connect(db_path) as conn:
        conn.isolation_level = None  # Manejo explícito de transacción atómica
        conn.execute("BEGIN IMMEDIATE;")
        try:
            patient_exists = conn.execute(
                "SELECT 1 FROM patients WHERE patient_id = ?",
                (target_pid,),
            ).fetchone()
            if patient_exists is None:
                conn.execute("ROLLBACK;")
                return {
                    "ok": False,
                    "error_code": "ERROR_PATIENT_NOT_FOUND",
                    "message": "No existe registro del paciente autenticado.",
                }

            _move_free_slots_to_future(conn)

            # 1. Buscar horario en la especialidad solicitada (comparación tolerante a tildes)
            open_slots = conn.execute(
                f"""
                SELECT slot_id, specialty, doctor_name, slot_datetime, min_priority
                FROM appointment_slots
                WHERE is_booked = 0
                  AND min_priority IN ({prio_placeholders})
                ORDER BY slot_datetime ASC
                """,
                tuple(eligible_min_priorities),
            ).fetchall()

            norm_requested_spec = _normalize_text(clean_specialty)
            chosen_slot = next(
                (
                    s
                    for s in open_slots
                    if norm_requested_spec in _normalize_text(s["specialty"])
                    or _normalize_text(s["specialty"]) in norm_requested_spec
                ),
                None,
            )
            fallback_used = False

            # 2. Si es CRITICA o ALTA y no queda cupo en la especialidad exacta, derivar a Urgencias/Medicina General
            if chosen_slot is None and normalized_priority in ("CRITICA", "ALTA"):
                chosen_slot = next(
                    (
                        s
                        for s in open_slots
                        if _normalize_text(s["specialty"])
                        in ("urgencias / triaje", "medicina general", "medicina interna")
                    ),
                    None,
                )
                fallback_used = chosen_slot is not None

            if chosen_slot is None:
                conn.execute("ROLLBACK;")
                return {
                    "ok": False,
                    "error_code": "ERROR_NO_SLOTS_AVAILABLE",
                    "message": (
                        f"No hay horarios disponibles en '{clean_specialty}' "
                        f"para prioridad {normalized_priority}."
                    ),
                }

            appointment_id = f"APT-{secrets.token_hex(4).upper()}"
            confirmation_code = f"BMX-{normalized_priority[:4]}-{secrets.token_hex(3).upper()}"
            created_at = _utc_now_iso()

            conn.execute(
                "UPDATE appointment_slots SET is_booked = 1 WHERE slot_id = ?",
                (chosen_slot["slot_id"],),
            )
            # La agenda de ejemplo tiene 12 horarios: cada uno que se ocupa reaparece una semana después,
            # para que las pruebas y la demostración no se queden sin citas
            conn.execute(
                """
                INSERT INTO appointment_slots (slot_id, specialty, doctor_name, slot_datetime, min_priority, is_booked)
                SELECT ?, specialty, doctor_name, strftime('%Y-%m-%dT%H:%M:%S', MAX(slot_datetime), '+7 days'), min_priority, 0
                FROM appointment_slots
                WHERE specialty = ? AND doctor_name = ? AND min_priority = ?
                """,
                (
                    f"SLOT-{secrets.token_hex(4).upper()}",
                    chosen_slot["specialty"],
                    chosen_slot["doctor_name"],
                    chosen_slot["min_priority"],
                ),
            )
            conn.execute(
                """
                INSERT INTO appointments (
                    appointment_id, confirmation_code, patient_id, slot_id,
                    specialty, doctor_name, priority, reason_summary,
                    scheduled_slot, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'CONFIRMED', ?)
                """,
                (
                    appointment_id,
                    confirmation_code,
                    target_pid,
                    chosen_slot["slot_id"],
                    chosen_slot["specialty"],
                    chosen_slot["doctor_name"],
                    normalized_priority,
                    clean_reason,
                    chosen_slot["slot_datetime"],
                    created_at,
                ),
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise

    return {
        "ok": True,
        "isolation_verified": True,
        "appointment": {
            "appointment_id": appointment_id,
            "confirmation_code": confirmation_code,
            "patient_id": target_pid,
            "slot_id": chosen_slot["slot_id"],
            "specialty": chosen_slot["specialty"],
            "doctor_name": chosen_slot["doctor_name"],
            "priority": normalized_priority,
            "scheduled_slot": chosen_slot["slot_datetime"],
            "reason_summary": clean_reason,
            "status": "CONFIRMED",
            "fallback_specialty_used": fallback_used,
            "created_at": created_at,
        },
        "emergency_reminder": (
            "Si presentas dolor torácico intenso, dificultad severa para respirar o "
            "pérdida de consciencia, acude inmediatamente a urgencias sin esperar tu cita."
            if normalized_priority == "CRITICA"
            else MANDATORY_MEDICAL_DISCLAIMER
        ),
    }


def list_appointments_impl(
    session_token: str,
    *,
    db_path: str | Path | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Citas del paciente de la sesión, de la más próxima a la más lejana."""
    try:
        claims = verify_session_token(session_token, secret=secret)
    except SessionAuthError as exc:
        return _auth_error_response(exc)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT confirmation_code, specialty, doctor_name, priority, scheduled_slot, reason_summary, status
            FROM appointments
            WHERE patient_id = ?
            ORDER BY scheduled_slot ASC
            LIMIT 20
            """,
            (claims.patient_id,),
        ).fetchall()
    return {"ok": True, "isolation_verified": True, "appointments": [dict(row) for row in rows]}


def save_draft_soap_note_impl(
    session_token: str,
    soap_json: dict[str, Any],
    specialty: str = "Orientación Clínica Baymax",
    *,
    requested_patient_id: str | None = None,
    db_path: str | Path | None = None,
    secret: str | None = None,
) -> dict[str, Any]:
    """Guarda un borrador de nota clínica SOAP SIEMPRE con `validated_by_doctor = 0`.

    Regla de seguridad: ningún llamador (paciente, LLM ni inyección dentro de
    `soap_json`) puede marcar la nota como validada por un médico a través de esta tool.
    """
    try:
        claims = verify_session_token(
            session_token,
            expected_patient_id=requested_patient_id,
            secret=secret,
        )
        target_pid = requested_patient_id or claims.patient_id
        assert_patient_access(claims, target_pid)
    except SessionAuthError as exc:
        return _auth_error_response(exc)

    if not isinstance(soap_json, dict):
        return {
            "ok": False,
            "error_code": "ERROR_INVALID_SOAP_FORMAT",
            "message": "soap_json debe ser un diccionario con las claves S, O, A y P.",
        }

    required_keys = ("S", "O", "A", "P")
    sanitized_soap: dict[str, str] = {}
    for key in required_keys:
        raw_val = soap_json.get(key)
        if not isinstance(raw_val, str) or not raw_val.strip():
            return {
                "ok": False,
                "error_code": "ERROR_INCOMPLETE_SOAP_NOTE",
                "message": f"Falta la sección SOAP obligatoria '{key}' o está vacía.",
            }
        sanitized_soap[key] = raw_val.strip()[:2000]

    # Nunca confiar en banderas de validación inyectadas dentro del JSON
    sanitized_soap["status"] = "DRAFT_PENDING_DOCTOR_VALIDATION"

    record_id = f"SOAP-{secrets.token_hex(4).upper()}"
    created_at = _utc_now_iso()
    visit_date = created_at[:10]
    clean_specialty = str(specialty).strip()[:80] or "Orientación Clínica Baymax"
    diagnosis_summary = f"[BORRADOR PRELIMINAR - PENDIENTE VALIDACIÓN MÉDICA] {sanitized_soap['A'][:220]}"

    with _connect(db_path) as conn:
        patient_exists = conn.execute(
            "SELECT 1 FROM patients WHERE patient_id = ?",
            (target_pid,),
        ).fetchone()
        if patient_exists is None:
            return {
                "ok": False,
                "error_code": "ERROR_PATIENT_NOT_FOUND",
                "message": "No existe registro del paciente autenticado.",
            }

        conn.execute(
            """
            INSERT INTO medical_records (
                record_id, patient_id, visit_date, specialty,
                diagnosis_summary, treating_doctor, soap_json,
                validated_by_doctor, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                record_id,
                target_pid,
                visit_date,
                clean_specialty,
                diagnosis_summary,
                "Pendiente de asignación médica (Borrador Baymax)",
                json.dumps(sanitized_soap, ensure_ascii=False),
                created_at,
            ),
        )
        conn.commit()

    return {
        "ok": True,
        "isolation_verified": True,
        "record_id": record_id,
        "patient_id": target_pid,
        "visit_date": visit_date,
        "validated_by_doctor": False,
        "status": "DRAFT_PENDING_DOCTOR_VALIDATION",
        "medical_validation_notice": MANDATORY_MEDICAL_DISCLAIMER,
    }

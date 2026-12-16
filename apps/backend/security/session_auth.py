"""Autenticación y aislamiento de sesión Zero-Trust con tokens HMAC-SHA256.

Regla de seguridad central:
Ninguna herramienta MCP ni endpoint clínico confía en un `patient_id` provisto
libremente en el prompt del usuario o generado por el LLM. Toda operación sobre
datos de pacientes exige un `session_token` firmado por el backend que vincula
criptográficamente la sesión a un único `patient_id` (y rol autorizado).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from typing import Literal

SessionRole = Literal["patient", "nurse", "reception", "doctor"]

_PATIENT_ID_PATTERN = re.compile(r"^P-\d{3,6}$")
_VALID_ROLES: tuple[str, ...] = ("patient", "nurse", "reception", "doctor")
# Mínimo privilegio: solo el médico puede tener varios pacientes asignados en un mismo token
_SINGLE_PATIENT_ROLES: tuple[str, ...] = ("patient", "nurse", "reception")
_DEFAULT_TTL_SECONDS = 3600
_MIN_SECRET_LENGTH = 16


class SessionAuthError(PermissionError):
    """Error base para fallos de autenticación o aislamiento de sesión."""

    def __init__(self, message: str, *, code: str = "ERROR_SESSION_AUTH") -> None:
        super().__init__(message)
        self.code = code


class SessionAuthConfigError(RuntimeError):
    """Error lanzado cuando la clave HMAC no está configurada de forma segura."""


class InvalidSessionTokenError(SessionAuthError):
    """El token tiene formato inválido, firma manipulada o claims corruptos."""

    def __init__(self, message: str = "Token de sesión inválido o manipulado.") -> None:
        super().__init__(message, code="ERROR_INVALID_SESSION_TOKEN")


class ExpiredSessionTokenError(SessionAuthError):
    """El token expiró y requiere renovar la sesión."""

    def __init__(self, message: str = "El token de sesión ha expirado.") -> None:
        super().__init__(message, code="ERROR_EXPIRED_SESSION_TOKEN")


class PatientIsolationError(SessionAuthError):
    """Intento de acceso a datos de un paciente fuera del ámbito del token."""

    def __init__(
        self,
        message: str = (
            "Acceso denegado: violación de aislamiento de contexto entre pacientes."
        ),
    ) -> None:
        super().__init__(message, code="ERROR_ISOLATION_VIOLATION")


@dataclass(frozen=True, slots=True)
class SessionClaims:
    """Claims verificados extraídos de un `session_token` HMAC-SHA256."""

    patient_id: str
    role: SessionRole
    session_id: str
    issued_at: int
    expires_at: int
    allowed_patient_ids: tuple[str, ...]

    def can_access_patient(self, target_patient_id: str) -> bool:
        """Indica si el titular del token está autorizado para acceder al paciente."""
        if not isinstance(target_patient_id, str):
            return False
        if self.role in _SINGLE_PATIENT_ROLES:
            return hmac.compare_digest(self.patient_id, target_patient_id)
        return target_patient_id in self.allowed_patient_ids


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    try:
        return base64.urlsafe_b64decode(encoded + padding)
    except Exception as exc:  # noqa: BLE001
        raise InvalidSessionTokenError("Codificación base64url inválida.") from exc


def get_hmac_secret(explicit_secret: str | None = None) -> bytes:
    """Obtiene y valida la clave secreta HMAC-SHA256.

    Nunca recurre a una clave hardcodeada silenciosa: exige que `explicit_secret`
    o la variable de entorno `SESSION_HMAC_SECRET` tengan al menos 16 caracteres.
    """
    raw_secret = explicit_secret if explicit_secret is not None else os.getenv("SESSION_HMAC_SECRET", "")
    raw_secret = raw_secret.strip()
    if len(raw_secret) < _MIN_SECRET_LENGTH:
        raise SessionAuthConfigError(
            "SESSION_HMAC_SECRET no está configurada o es demasiado corta "
            f"(mínimo {_MIN_SECRET_LENGTH} caracteres)."
        )
    return raw_secret.encode("utf-8")


def validate_patient_id_format(patient_id: str) -> str:
    """Valida el formato estricto `P-XXX` para evitar inyecciones o IDs malformados."""
    if not isinstance(patient_id, str) or not _PATIENT_ID_PATTERN.fullmatch(patient_id.strip()):
        raise ValueError(
            f"Formato de patient_id inválido: {patient_id!r}. Se esperaba 'P-001'..'P-999999'."
        )
    return patient_id.strip()


def _sign_payload(payload_b64: str, secret_bytes: bytes) -> str:
    digest = hmac.new(secret_bytes, payload_b64.encode("ascii"), hashlib.sha256).digest()
    return _b64url_encode(digest)


def create_session_token(
    patient_id: str,
    role: SessionRole = "patient",
    *,
    ttl_seconds: int | None = None,
    session_id: str | None = None,
    assigned_patient_ids: list[str] | tuple[str, ...] | None = None,
    secret: str | None = None,
    now_ts: int | None = None,
) -> str:
    """Genera un token firmado HMAC-SHA256 vinculado a un paciente y rol.

    - Para `role="patient"`, el ámbito queda fijado estrictamente a `[patient_id]`.
    - Para `role="doctor"`, permite incluir pacientes explícitamente asignados
      (incluyendo siempre `patient_id` como paciente activo de la consulta).
    """
    normalized_pid = validate_patient_id_format(patient_id)
    if role not in _VALID_ROLES:
        raise ValueError(f"Rol no permitido: {role!r}. Roles válidos: {_VALID_ROLES}.")

    if ttl_seconds is None:
        env_ttl = os.getenv("SESSION_TOKEN_TTL_SECONDS", str(_DEFAULT_TTL_SECONDS))
        ttl_seconds = int(env_ttl)
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds debe ser un entero positivo.")

    issued_at = int(now_ts if now_ts is not None else time.time())
    expires_at = issued_at + ttl_seconds
    resolved_session_id = session_id or f"ses_{secrets.token_hex(12)}"

    if role in _SINGLE_PATIENT_ROLES:
        allowed = [normalized_pid]
    else:
        raw_allowed = list(assigned_patient_ids or [normalized_pid])
        validated = [validate_patient_id_format(pid) for pid in raw_allowed]
        if normalized_pid not in validated:
            validated.insert(0, normalized_pid)
        # Eliminar duplicados preservando el orden
        allowed = list(dict.fromkeys(validated))

    payload = {
        "v": 1,
        "pid": normalized_pid,
        "role": role,
        "sid": resolved_session_id,
        "iat": issued_at,
        "exp": expires_at,
        "scope": allowed,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    signature_b64 = _sign_payload(payload_b64, get_hmac_secret(secret))
    return f"{payload_b64}.{signature_b64}"


def verify_session_token(
    token: str,
    *,
    expected_patient_id: str | None = None,
    required_role: SessionRole | None = None,
    secret: str | None = None,
    now_ts: int | None = None,
) -> SessionClaims:
    """Verifica firma HMAC, expiración, formato, rol y aislamiento del paciente."""
    if not isinstance(token, str) or "." not in token:
        raise InvalidSessionTokenError("Formato de token inválido.")

    parts = token.strip().split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise InvalidSessionTokenError("Estructura de token inválida.")

    payload_b64, provided_sig = parts
    expected_sig = _sign_payload(payload_b64, get_hmac_secret(secret))
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise InvalidSessionTokenError("Firma HMAC inválida: posible manipulación del token.")

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except SessionAuthError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidSessionTokenError("Payload JSON del token corrupto.") from exc

    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise InvalidSessionTokenError("Versión o estructura de payload no soportada.")

    try:
        pid = validate_patient_id_format(str(payload["pid"]))
        role = payload["role"]
        sid = str(payload["sid"])
        iat = int(payload["iat"])
        exp = int(payload["exp"])
        raw_scope = payload.get("scope", [pid])
        if role not in _VALID_ROLES or not sid or not isinstance(raw_scope, list):
            raise InvalidSessionTokenError("Claims obligatorios inválidos en el token.")
        scope = tuple(validate_patient_id_format(str(item)) for item in raw_scope)
    except SessionAuthError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InvalidSessionTokenError("Claims malformados en el token.") from exc

    if role in _SINGLE_PATIENT_ROLES and scope != (pid,):
        raise InvalidSessionTokenError(
            "Inconsistencia de seguridad: token de paciente con múltiples IDs."
        )

    current_ts = int(now_ts if now_ts is not None else time.time())
    if current_ts > exp:
        raise ExpiredSessionTokenError()

    claims = SessionClaims(
        patient_id=pid,
        role=role,
        session_id=sid,
        issued_at=iat,
        expires_at=exp,
        allowed_patient_ids=scope,
    )

    if required_role is not None and claims.role != required_role:
        raise SessionAuthError(
            f"Permisos insuficientes: se requiere rol '{required_role}'.",
            code="ERROR_FORBIDDEN_ROLE",
        )

    if expected_patient_id is not None:
        assert_patient_access(claims, expected_patient_id)

    return claims


def assert_patient_access(claims: SessionClaims, target_patient_id: str) -> None:
    """Verifica que `claims` pueda acceder a `target_patient_id` o lanza `PatientIsolationError`."""
    try:
        normalized_target = validate_patient_id_format(target_patient_id)
    except ValueError as exc:
        raise PatientIsolationError(
            "Acceso denegado: identificador de paciente inválido."
        ) from exc

    if not claims.can_access_patient(normalized_target):
        raise PatientIsolationError(
            "ERROR_ISOLATION_VIOLATION: la sesión autenticada no tiene permiso "
            "para acceder al historial de otro paciente."
        )


def pseudonymize_patient_id(patient_id: str, *, secret: str | None = None) -> str:
    """Genera un seudónimo determinista irreversible para logs de auditoría sin PII."""
    normalized_pid = validate_patient_id_format(patient_id)
    digest = hmac.new(
        get_hmac_secret(secret),
        f"audit-pid:{normalized_pid}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"PAT-{digest[:12]}"

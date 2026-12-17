"""Bitácora de auditoría inmutable (JSONL con encadenamiento SHA-256) y cero PII.

Cada registro:
1. Enmascara toda PII mediante `mask_payload` (Presidio + regex locales) ANTES de escribirse.
2. Sustituye `patient_id` por su seudónimo irreversible (`PAT-xxxxxxxxxxxx`).
3. Encadena `prev_hash` -> `entry_hash = sha256(...)` para detectar manipulaciones posteriores.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apps.backend.security.pii_masker import mask_payload
from apps.backend.security.session_auth import pseudonymize_patient_id

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_AUDIT_LOG_PATH = _REPO_ROOT / "logs" / "audit_chain.jsonl"
GENESIS_HASH = "0" * 64

_WRITE_LOCK = threading.Lock()


def _compute_entry_hash(entry_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(
        entry_without_hash,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class AuditChainLogger:
    """Escritor y verificador de auditoría encadenada SHA-256 libre de PII."""

    def __init__(
        self,
        log_path: str | Path = DEFAULT_AUDIT_LOG_PATH,
        *,
        secret: str | None = None,
        use_presidio: bool = True,
    ) -> None:
        self.log_path = Path(log_path)
        self.secret = secret
        self.use_presidio = use_presidio

    def _read_tail_state(self) -> tuple[int, str]:
        if not self.log_path.exists():
            return 0, GENESIS_HASH
        last_line = ""
        count = 0
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    count += 1
                    last_line = stripped
        if not last_line:
            return 0, GENESIS_HASH
        try:
            last_obj = json.loads(last_line)
        except json.JSONDecodeError:
            # Línea rota (un corte de luz, o alguien la editó): antes cada consulta fallaba desde ese
            # momento. Se sigue escribiendo y la verificación seguirá señalando esa línea.
            return count, hashlib.sha256(last_line.encode("utf-8")).hexdigest()
        return count, str(last_obj.get("entry_hash", GENESIS_HASH))

    def log_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        patient_id: str | None = None,
        session_id: str = "anonymous",
        severity: str = "INFO",
        extra_pii_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Enmascara PII, encadena SHA-256 y persiste una entrada inmutable en JSONL."""
        sanitized_payload = mask_payload(
            payload,
            extra_names=extra_pii_names,
            use_presidio=self.use_presidio,
        )

        patient_pseudo = "ANON"
        if patient_id:
            try:
                patient_pseudo = pseudonymize_patient_id(patient_id, secret=self.secret)
            except Exception:  # noqa: BLE001
                patient_pseudo = "INVALID_PID"

        with _WRITE_LOCK:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            seq, prev_hash = self._read_tail_state()
            entry_core = {
                "seq": seq + 1,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event_type": event_type,
                "severity": severity,
                "session_id": session_id,
                "patient_pseudonym": patient_pseudo,
                "payload": sanitized_payload,
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_entry_hash(entry_core)
            full_entry = {**entry_core, "entry_hash": entry_hash}
            new_file = not self.log_path.exists()
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(full_entry, ensure_ascii=False) + "\n")
            if new_file and os.name == "posix":
                os.chmod(self.log_path, 0o600)  # Solo el usuario que corre Baymax (OWASP LLM02)

        return full_entry

    def read_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Devuelve las últimas `limit` entradas de auditoría (más recientes primero)."""
        if not self.log_path.exists():
            return []
        lines = [
            line.strip()
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected = lines[-max(1, min(limit, 500)) :]
        entries = []
        for item in reversed(selected):
            try:
                entries.append(json.loads(item))
            except json.JSONDecodeError:
                continue  # La verificación de la cadena ya avisa de la línea dañada
        return entries

    def verify_chain(self) -> dict[str, Any]:
        """Verifica la integridad criptográfica SHA-256 de toda la bitácora."""
        if not self.log_path.exists():
            return {
                "valid": True,
                "entries_checked": 0,
                "message": "Bitácora vacía (íntegra).",
            }

        expected_prev = GENESIS_HASH
        checked = 0
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                checked += 1
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "corrupted_line": line_no,
                        "message": f"JSON corrupto en la línea {line_no}.",
                    }

                if entry.get("prev_hash") != expected_prev:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "corrupted_line": line_no,
                        "message": f"Ruptura de encadenamiento prev_hash en la línea {line_no}.",
                    }

                stored_hash = entry.get("entry_hash")
                entry_core = {k: v for k, v in entry.items() if k != "entry_hash"}
                recomputed = _compute_entry_hash(entry_core)
                if stored_hash != recomputed:
                    return {
                        "valid": False,
                        "entries_checked": checked,
                        "corrupted_line": line_no,
                        "message": f"Manipulación detectada (hash alterado) en la línea {line_no}.",
                    }
                expected_prev = stored_hash

        return {
            "valid": True,
            "entries_checked": checked,
            "head_hash": expected_prev,
            "message": f"Cadena criptográfica SHA-256 100% íntegra ({checked} registros verificados).",
        }

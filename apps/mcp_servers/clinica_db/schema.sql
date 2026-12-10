-- ============================================================================
-- Baymax Clinical Assistant — Esquema SQLite de la Clínica (MCP clinica-db)
-- Todas las consultas de aplicación deben ejecutarse con parámetros enlazados.
-- ============================================================================

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    national_id TEXT NOT NULL UNIQUE,
    age INTEGER NOT NULL CHECK (age >= 0 AND age <= 130),
    sex TEXT NOT NULL CHECK (sex IN ('M', 'F')),
    height_cm REAL NOT NULL CHECK (height_cm > 30 AND height_cm < 260),
    weight_kg REAL NOT NULL CHECK (weight_kg > 1 AND weight_kg < 400),
    blood_type TEXT NOT NULL,
    allergies_json TEXT NOT NULL DEFAULT '[]',
    chronic_conditions_json TEXT NOT NULL DEFAULT '[]',
    active_meds_json TEXT NOT NULL DEFAULT '[]',
    emergency_contact TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS medical_records (
    record_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    visit_date TEXT NOT NULL,
    specialty TEXT NOT NULL,
    diagnosis_summary TEXT NOT NULL,
    treating_doctor TEXT NOT NULL,
    soap_json TEXT NOT NULL,
    validated_by_doctor INTEGER NOT NULL DEFAULT 0 CHECK (validated_by_doctor IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_medical_records_patient_date
    ON medical_records (patient_id, visit_date DESC);

CREATE TABLE IF NOT EXISTS pharmacy_inventory (
    med_id TEXT PRIMARY KEY,
    generic_name TEXT NOT NULL,
    brand_name TEXT NOT NULL,
    active_ingredient TEXT NOT NULL,
    therapeutic_class TEXT NOT NULL,
    strength TEXT NOT NULL,
    form TEXT NOT NULL,
    stock_qty INTEGER NOT NULL CHECK (stock_qty >= 0),
    requires_prescription INTEGER NOT NULL CHECK (requires_prescription IN (0, 1)),
    allergy_tags_json TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_pharmacy_generic
    ON pharmacy_inventory (generic_name);
CREATE INDEX IF NOT EXISTS idx_pharmacy_active_ingredient
    ON pharmacy_inventory (active_ingredient);

CREATE TABLE IF NOT EXISTS appointment_slots (
    slot_id TEXT PRIMARY KEY,
    specialty TEXT NOT NULL,
    doctor_name TEXT NOT NULL,
    slot_datetime TEXT NOT NULL,
    min_priority TEXT NOT NULL CHECK (min_priority IN ('CRITICA', 'ALTA', 'MEDIA', 'BAJA')),
    is_booked INTEGER NOT NULL DEFAULT 0 CHECK (is_booked IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_slots_availability
    ON appointment_slots (is_booked, specialty, slot_datetime ASC);

CREATE TABLE IF NOT EXISTS appointments (
    appointment_id TEXT PRIMARY KEY,
    confirmation_code TEXT NOT NULL UNIQUE,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
    slot_id TEXT NOT NULL REFERENCES appointment_slots(slot_id),
    specialty TEXT NOT NULL,
    doctor_name TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('CRITICA', 'ALTA', 'MEDIA', 'BAJA')),
    reason_summary TEXT NOT NULL,
    scheduled_slot TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'CONFIRMED' CHECK (status IN ('CONFIRMED', 'CANCELLED', 'COMPLETED')),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_appointments_patient
    ON appointments (patient_id, created_at DESC);

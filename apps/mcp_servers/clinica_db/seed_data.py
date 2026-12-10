"""Generador de datos sintéticos para la base de datos de la clínica (MCP clinica-db).

Todos los registros son 100% ficticios y diseñados específicamente para probar:
- Aislamiento de contexto entre pacientes (P-001 vs P-002..P-008).
- Detección de alergias e interacciones medicamentosas (penicilina, AINEs, sulfas).
- Consulta de stock en farmacia con alternativas terapéuticas cuando stock_qty = 0.
- Agendado de citas médicas según prioridad clínica (CRITICA, ALTA, MEDIA, BAJA).
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

# Permitir ejecución directa como script o como módulo (-m)
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
DEFAULT_DB_PATH = _REPO_ROOT / "data" / "clinica.db"


PATIENTS_SEED: list[dict[str, object]] = [
    {
        "patient_id": "P-001",
        "full_name": "Carlos Eduardo Mendoza",
        "national_id": "V-18.452.901",
        "age": 42,
        "sex": "M",
        "height_cm": 174.0,
        "weight_kg": 86.0,
        "blood_type": "O+",
        "allergies": ["penicilina", "amoxicilina"],
        "chronic_conditions": ["hipertension arterial estadio 1", "prediabetes"],
        "active_meds": ["losartan 50 mg VO c/24h"],
        "emergency_contact": "Elena Mendoza (Esposa) +58-414-5550101",
        "created_at": "2025-02-10T09:00:00Z",
    },
    {
        "patient_id": "P-002",
        "full_name": "María Fernanda Rodríguez",
        "national_id": "V-21.309.442",
        "age": 34,
        "sex": "F",
        "height_cm": 163.0,
        "weight_kg": 60.0,
        "blood_type": "A+",
        "allergies": ["ibuprofeno", "aines", "aspirina"],
        "chronic_conditions": ["asma bronquial intermitente leve"],
        "active_meds": ["salbutamol 100 mcg inhalador PRN"],
        "emergency_contact": "Andrés Rodríguez (Hermano) +58-412-5550102",
        "created_at": "2025-03-14T10:30:00Z",
    },
    {
        "patient_id": "P-003",
        "full_name": "José Gregorio Torres",
        "national_id": "V-11.884.210",
        "age": 61,
        "sex": "M",
        "height_cm": 170.0,
        "weight_kg": 88.5,
        "blood_type": "B+",
        "allergies": ["sulfamidas", "trimetoprim-sulfametoxazol"],
        "chronic_conditions": ["diabetes mellitus tipo 2", "dislipidemia mixta"],
        "active_meds": ["metformina 850 mg VO c/12h", "atorvastatina 20 mg VO noche"],
        "emergency_contact": "Carmen Torres (Hija) +58-424-5550103",
        "created_at": "2024-11-05T14:15:00Z",
    },
    {
        "patient_id": "P-004",
        "full_name": "Ana Lucía Herrera",
        "national_id": "V-25.710.338",
        "age": 28,
        "sex": "F",
        "height_cm": 165.0,
        "weight_kg": 56.0,
        "blood_type": "O-",
        "allergies": [],
        "chronic_conditions": ["antecedente de anemia ferropenica"],
        "active_meds": ["sulfato ferroso 300 mg VO c/24h"],
        "emergency_contact": "Lucía Herrera (Madre) +58-416-5550104",
        "created_at": "2025-05-20T08:45:00Z",
    },
    {
        "patient_id": "P-005",
        "full_name": "Luis Alberto Ramírez",
        "national_id": "V-13.204.519",
        "age": 55,
        "sex": "M",
        "height_cm": 178.0,
        "weight_kg": 92.0,
        "blood_type": "A-",
        "allergies": ["contraste yodado"],
        "chronic_conditions": [
            "hipertension arterial",
            "enfermedad renal cronica estadio 2",
        ],
        "active_meds": ["enalapril 10 mg VO c/12h", "amlodipino 5 mg VO c/24h"],
        "emergency_contact": "Sofía Ramírez (Esposa) +58-414-5550105",
        "created_at": "2024-09-12T11:20:00Z",
    },
    {
        "patient_id": "P-006",
        "full_name": "Valentina Sofía Morales",
        "national_id": "V-29.881.004",
        "age": 19,
        "sex": "F",
        "height_cm": 160.0,
        "weight_kg": 53.0,
        "blood_type": "AB+",
        "allergies": ["dipirona", "metamizol"],
        "chronic_conditions": ["migrana sin aura"],
        "active_meds": [],
        "emergency_contact": "Marcos Morales (Padre) +58-412-5550106",
        "created_at": "2025-06-01T15:00:00Z",
    },
    {
        "patient_id": "P-007",
        "full_name": "Roberto Antonio Castillo",
        "national_id": "V-09.441.782",
        "age": 68,
        "sex": "M",
        "height_cm": 172.0,
        "weight_kg": 79.0,
        "blood_type": "O+",
        "allergies": ["mariscos"],
        "chronic_conditions": [
            "fibrilacion auricular cronica",
            "hipertension arterial",
        ],
        "active_meds": ["warfarina 5 mg VO c/24h", "bisoprolol 5 mg VO c/24h"],
        "emergency_contact": "Patricia Castillo (Hija) +58-424-5550107",
        "created_at": "2024-07-19T09:10:00Z",
    },
    {
        "patient_id": "P-008",
        "full_name": "Camila Andrea Vargas",
        "national_id": "V-16.905.112",
        "age": 47,
        "sex": "F",
        "height_cm": 162.0,
        "weight_kg": 68.0,
        "blood_type": "B-",
        "allergies": [],
        "chronic_conditions": ["hipotiroidismo primario"],
        "active_meds": ["levotiroxina 50 mcg VO en ayunas"],
        "emergency_contact": "Diego Vargas (Esposo) +58-414-5550108",
        "created_at": "2025-01-22T13:05:00Z",
    },
]

MEDICAL_RECORDS_SEED: list[dict[str, object]] = [
    {
        "record_id": "REC-1001",
        "patient_id": "P-001",
        "visit_date": "2026-08-15",
        "specialty": "Medicina Interna",
        "diagnosis_summary": "Control de hipertensión arterial estadio 1 y glucemia en ayunas alterada.",
        "treating_doctor": "Dra. Gabriela Salazar",
        "soap": {
            "S": "Paciente acude a control semestral. Refiere cefalea occipital ocasional sin disnea ni dolor torácico.",
            "O": "PA 138/86 mmHg, FC 74 lpm, IMC 28.4 kg/m2. Glucosa ayunas previa 114 mg/dL, HbA1c 6.0%.",
            "A": "Hipertensión arterial estadio 1 parcialmente controlada; prediabetes.",
            "P": "Continuar losartán 50 mg/día, plan nutricional hiposódico, actividad física 150 min/sem, repetir perfil metabólico en 3 meses.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-08-15T10:20:00Z",
    },
    {
        "record_id": "REC-1002",
        "patient_id": "P-001",
        "visit_date": "2025-11-03",
        "specialty": "Urgencias / Triaje",
        "diagnosis_summary": "Urticaria aguda secundaria a amoxicilina (confirmada alergia a betalactámicos).",
        "treating_doctor": "Dr. Ricardo Peña",
        "soap": {
            "S": "Prurito generalizado y habones 2 horas después de primera dosis de amoxicilina por faringitis.",
            "O": "Lesiones habonosas en tronco y brazos, sin estridor ni broncoespasmo. SatO2 98%.",
            "A": "Reacción alérgica cutánea a penicilina/amoxicilina.",
            "P": "Suspender amoxicilina de forma permanente, registrar alergia en historia clínica, loratadina 10 mg/día por 5 días.",
        },
        "validated_by_doctor": 1,
        "created_at": "2025-11-03T18:45:00Z",
    },
    {
        "record_id": "REC-1003",
        "patient_id": "P-002",
        "visit_date": "2026-09-21",
        "specialty": "Neumología",
        "diagnosis_summary": "Control de asma bronquial leve; broncoespasmo inducido por AINEs documentado.",
        "treating_doctor": "Dr. Héctor Medina",
        "soap": {
            "S": "Episodios esporádicos de tos nocturna con cambios de clima; niega uso frecuente de rescatador.",
            "O": "Auscultación pulmonar limpia, SatO2 99%, pico flujo espiratorio 94% del predicho.",
            "A": "Asma intermitente leve controlada; intolerancia respiratoria a AINEs.",
            "P": "Mantener salbutamol PRN, evitar estrictamente ibuprofeno/aspirina/naproxeno, usar paracetamol como analgésico preferente.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-09-21T11:10:00Z",
    },
    {
        "record_id": "REC-1004",
        "patient_id": "P-003",
        "visit_date": "2026-10-04",
        "specialty": "Endocrinología",
        "diagnosis_summary": "Seguimiento de diabetes mellitus tipo 2 con HbA1c 7.4%.",
        "treating_doctor": "Dra. Patricia Navarro",
        "soap": {
            "S": "Adherencia regular a metformina, refiere fatiga vespertina leve.",
            "O": "Glucosa ayunas 146 mg/dL, HbA1c 7.4%, creatinina 0.98 mg/dL, LDL 118 mg/dL.",
            "A": "Diabetes tipo 2 con control glucémico subóptimo.",
            "P": "Reforzar dieta baja en carbohidratos simples, mantener metformina 850 mg c/12h y atorvastatina 20 mg, control en 90 días.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-10-04T09:30:00Z",
    },
    {
        "record_id": "REC-1005",
        "patient_id": "P-004",
        "visit_date": "2026-07-18",
        "specialty": "Medicina General",
        "diagnosis_summary": "Anemia microcítica hipocrómica leve en tratamiento con hierro oral.",
        "treating_doctor": "Dra. Mariana Delgado",
        "soap": {
            "S": "Astenia y palidez conjuntival discreta durante el último mes.",
            "O": "Hemoglobina 10.6 g/dL, VCM 76 fL, ferritina 11 ng/mL.",
            "A": "Anemia ferropénica leve.",
            "P": "Iniciar sulfato ferroso 300 mg/día con vitamina C, reevaluar hematología completa en 8 semanas.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-07-18T14:00:00Z",
    },
    {
        "record_id": "REC-1006",
        "patient_id": "P-005",
        "visit_date": "2026-09-02",
        "specialty": "Medicina Interna",
        "diagnosis_summary": "Control nefroprotector en hipertensión y ERC estadio 2.",
        "treating_doctor": "Dra. Gabriela Salazar",
        "soap": {
            "S": "Asintomático, sin edemas en miembros inferiores.",
            "O": "PA 130/80 mmHg, creatinina 1.32 mg/dL, TFG estimada 64 mL/min, potasio 4.5 mEq/L.",
            "A": "ERC estadio 2 estable e HTA controlada.",
            "P": "Continuar enalapril y amlodipino, evitar AINEs nefrotóxicos y medios de contraste yodados.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-09-02T16:15:00Z",
    },
    {
        "record_id": "REC-1007",
        "patient_id": "P-006",
        "visit_date": "2026-08-27",
        "specialty": "Medicina General",
        "diagnosis_summary": "Cefalea migrañosa episódica sin signos de alarma.",
        "treating_doctor": "Dra. Mariana Delgado",
        "soap": {
            "S": "Cefalea hemicraneal pulsátil 2 veces al mes con fotofobia leve; niega fiebre o rigidez nucal.",
            "O": "Examen neurológico normal, fondo de ojo sin papiledema.",
            "A": "Migraña sin aura.",
            "P": "Higiene del sueño, diario de desencadenantes, evitar dipirona por alergia registrada.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-08-27T11:50:00Z",
    },
    {
        "record_id": "REC-1008",
        "patient_id": "P-007",
        "visit_date": "2026-10-12",
        "specialty": "Cardiología",
        "diagnosis_summary": "Control de anticoagulación en fibrilación auricular crónica.",
        "treating_doctor": "Dr. Fernando Quintero",
        "soap": {
            "S": "Sin palpitaciones rápidas ni episodios de sangrado gingival o equimosis.",
            "O": "FC 68 lpm irregular, PA 126/78 mmHg, INR 2.4 (en rango terapéutico 2.0-3.0).",
            "A": "Fibrilación auricular con frecuencia controlada e INR en meta.",
            "P": "Mantener warfarina 5 mg/día y bisoprolol 5 mg/día; precaución estricta con interacciones medicamentosas (AINEs, macrólidos).",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-10-12T08:40:00Z",
    },
    {
        "record_id": "REC-1009",
        "patient_id": "P-008",
        "visit_date": "2026-09-30",
        "specialty": "Endocrinología",
        "diagnosis_summary": "Hipotiroidismo primario compensado con levotiroxina.",
        "treating_doctor": "Dra. Patricia Navarro",
        "soap": {
            "S": "Mejoría de somnolencia, toma levotiroxina 45 minutos antes del desayuno.",
            "O": "TSH 2.1 mUI/L, T4 libre 1.2 ng/dL, FC 70 lpm.",
            "A": "Hipotiroidismo primario eutiroideo.",
            "P": "Continuar levotiroxina 50 mcg/día, repetir TSH en 6 meses.",
        },
        "validated_by_doctor": 1,
        "created_at": "2026-09-30T10:00:00Z",
    },
]

# 25 medicamentos realistas (5 con stock=0 para probar búsqueda de alternativas)
PHARMACY_SEED: list[dict[str, object]] = [
    {
        "med_id": "MED-001",
        "generic_name": "Amoxicilina",
        "brand_name": "Amoxal",
        "active_ingredient": "Amoxicilina trihidrato",
        "therapeutic_class": "antibiotico_betalactamico",
        "strength": "500 mg",
        "form": "Cápsulas",
        "stock_qty": 45,
        "requires_prescription": 1,
        "allergy_tags": ["penicilina", "amoxicilina", "betalactamico"],
    },
    {
        "med_id": "MED-002",
        "generic_name": "Amoxicilina + Ácido Clavulánico",
        "brand_name": "Augmentin",
        "active_ingredient": "Amoxicilina / Ácido clavulánico",
        "therapeutic_class": "antibiotico_betalactamico",
        "strength": "875/125 mg",
        "form": "Tabletas",
        "stock_qty": 0,  # Sin stock
        "requires_prescription": 1,
        "allergy_tags": ["penicilina", "amoxicilina", "betalactamico"],
    },
    {
        "med_id": "MED-003",
        "generic_name": "Azitromicina",
        "brand_name": "Zitromax",
        "active_ingredient": "Azitromicina dihidrato",
        "therapeutic_class": "antibiotico_macrolido",
        "strength": "500 mg",
        "form": "Tabletas",
        "stock_qty": 28,
        "requires_prescription": 1,
        "allergy_tags": ["macrolido"],
    },
    {
        "med_id": "MED-004",
        "generic_name": "Claritromicina",
        "brand_name": "Klaricid",
        "active_ingredient": "Claritromicina",
        "therapeutic_class": "antibiotico_macrolido",
        "strength": "500 mg",
        "form": "Tabletas",
        "stock_qty": 18,
        "requires_prescription": 1,
        "allergy_tags": ["macrolido"],
    },
    {
        "med_id": "MED-005",
        "generic_name": "Cefalexina",
        "brand_name": "Keflex",
        "active_ingredient": "Cefalexina monohidrato",
        "therapeutic_class": "antibiotico_betalactamico",
        "strength": "500 mg",
        "form": "Cápsulas",
        "stock_qty": 12,
        "requires_prescription": 1,
        "allergy_tags": ["cefalosporina", "betalactamico"],
    },
    {
        "med_id": "MED-006",
        "generic_name": "Ibuprofeno",
        "brand_name": "Advil",
        "active_ingredient": "Ibuprofeno",
        "therapeutic_class": "analgesico_aine",
        "strength": "400 mg",
        "form": "Tabletas",
        "stock_qty": 60,
        "requires_prescription": 0,
        "allergy_tags": ["ibuprofeno", "aines"],
    },
    {
        "med_id": "MED-007",
        "generic_name": "Naproxeno",
        "brand_name": "Apronax",
        "active_ingredient": "Naproxeno sódico",
        "therapeutic_class": "analgesico_aine",
        "strength": "500 mg",
        "form": "Tabletas",
        "stock_qty": 0,  # Sin stock
        "requires_prescription": 0,
        "allergy_tags": ["naproxeno", "aines"],
    },
    {
        "med_id": "MED-008",
        "generic_name": "Paracetamol",
        "brand_name": "Atamel",
        "active_ingredient": "Acetaminofén / Paracetamol",
        "therapeutic_class": "analgesico_antipiretico",
        "strength": "500 mg",
        "form": "Tabletas",
        "stock_qty": 120,
        "requires_prescription": 0,
        "allergy_tags": ["paracetamol", "acetaminofen"],
    },
    {
        "med_id": "MED-009",
        "generic_name": "Paracetamol Forte",
        "brand_name": "Tachipirin Forte",
        "active_ingredient": "Acetaminofén / Paracetamol",
        "therapeutic_class": "analgesico_antipiretico",
        "strength": "1000 mg",
        "form": "Tabletas",
        "stock_qty": 0,  # Sin stock -> debe sugerir MED-008 (500 mg)
        "requires_prescription": 0,
        "allergy_tags": ["paracetamol", "acetaminofen"],
    },
    {
        "med_id": "MED-010",
        "generic_name": "Losartán",
        "brand_name": "Cozaar",
        "active_ingredient": "Losartán potásico",
        "therapeutic_class": "antihipertensivo_ara2",
        "strength": "50 mg",
        "form": "Tabletas",
        "stock_qty": 50,
        "requires_prescription": 1,
        "allergy_tags": ["ara2"],
    },
    {
        "med_id": "MED-011",
        "generic_name": "Amlodipino",
        "brand_name": "Norvasc",
        "active_ingredient": "Amlodipino besilato",
        "therapeutic_class": "antihipertensivo_calcioantagonista",
        "strength": "5 mg",
        "form": "Tabletas",
        "stock_qty": 35,
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-012",
        "generic_name": "Enalapril",
        "brand_name": "Renitec",
        "active_ingredient": "Enalapril maleato",
        "therapeutic_class": "antihipertensivo_ieca",
        "strength": "10 mg",
        "form": "Tabletas",
        "stock_qty": 0,  # Sin stock
        "requires_prescription": 1,
        "allergy_tags": ["ieca"],
    },
    {
        "med_id": "MED-013",
        "generic_name": "Captopril",
        "brand_name": "Capoten",
        "active_ingredient": "Captopril",
        "therapeutic_class": "antihipertensivo_ieca",
        "strength": "25 mg",
        "form": "Tabletas",
        "stock_qty": 30,
        "requires_prescription": 1,
        "allergy_tags": ["ieca"],
    },
    {
        "med_id": "MED-014",
        "generic_name": "Metformina",
        "brand_name": "Glucofage",
        "active_ingredient": "Metformina clorhidrato",
        "therapeutic_class": "antidiabetico_biguanida",
        "strength": "850 mg",
        "form": "Tabletas",
        "stock_qty": 75,
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-015",
        "generic_name": "Glibenclamida",
        "brand_name": "Daonil",
        "active_ingredient": "Glibenclamida",
        "therapeutic_class": "antidiabetico_sulfonilurea",
        "strength": "5 mg",
        "form": "Tabletas",
        "stock_qty": 20,
        "requires_prescription": 1,
        "allergy_tags": ["sulfamida"],
    },
    {
        "med_id": "MED-016",
        "generic_name": "Atorvastatina",
        "brand_name": "Lipitor",
        "active_ingredient": "Atorvastatina cálcica",
        "therapeutic_class": "hipolipemiante_estatina",
        "strength": "20 mg",
        "form": "Tabletas",
        "stock_qty": 40,
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-017",
        "generic_name": "Omeprazol",
        "brand_name": "Losec",
        "active_ingredient": "Omeprazol",
        "therapeutic_class": "gastroprotector_ibp",
        "strength": "20 mg",
        "form": "Cápsulas",
        "stock_qty": 80,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-018",
        "generic_name": "Salbutamol",
        "brand_name": "Ventolin",
        "active_ingredient": "Salbutamol sulfato",
        "therapeutic_class": "broncodilatador_respiratorio",
        "strength": "100 mcg/dosis",
        "form": "Inhalador presurizado",
        "stock_qty": 15,
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-019",
        "generic_name": "Budesonida",
        "brand_name": "Pulmicort",
        "active_ingredient": "Budesonida",
        "therapeutic_class": "broncodilatador_respiratorio",
        "strength": "200 mcg/dosis",
        "form": "Inhalador",
        "stock_qty": 0,  # Sin stock
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-020",
        "generic_name": "Loratadina",
        "brand_name": "Clarityne",
        "active_ingredient": "Loratadina",
        "therapeutic_class": "antihistaminico",
        "strength": "10 mg",
        "form": "Tabletas",
        "stock_qty": 55,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-021",
        "generic_name": "Cetirizina",
        "brand_name": "Zyrtec",
        "active_ingredient": "Cetirizina diclorhidrato",
        "therapeutic_class": "antihistaminico",
        "strength": "10 mg",
        "form": "Tabletas",
        "stock_qty": 32,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-022",
        "generic_name": "Sulfato Ferroso",
        "brand_name": "Fer-In-Sol",
        "active_ingredient": "Hierro elemental (Sulfato ferroso)",
        "therapeutic_class": "suplemento_hematinico",
        "strength": "300 mg",
        "form": "Tabletas",
        "stock_qty": 42,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-023",
        "generic_name": "Ácido Fólico",
        "brand_name": "Folacid",
        "active_ingredient": "Ácido fólico",
        "therapeutic_class": "suplemento_hematinico",
        "strength": "5 mg",
        "form": "Tabletas",
        "stock_qty": 65,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-024",
        "generic_name": "Levotiroxina",
        "brand_name": "Eutirox",
        "active_ingredient": "Levotiroxina sódica",
        "therapeutic_class": "hormona_tiroidea",
        "strength": "50 mcg",
        "form": "Tabletas",
        "stock_qty": 25,
        "requires_prescription": 1,
        "allergy_tags": [],
    },
    {
        "med_id": "MED-025",
        "generic_name": "Sales de Rehidratación Oral",
        "brand_name": "Pedialyte / SRO OMS",
        "active_ingredient": "Glucosa + Sodio + Potasio + Citrato",
        "therapeutic_class": "hidratacion_oral",
        "strength": "Sobre 20.5 g",
        "form": "Polvo para solución oral",
        "stock_qty": 90,
        "requires_prescription": 0,
        "allergy_tags": [],
    },
]

# 12 horarios disponibles distribuidos por especialidad y prioridad de triaje
APPOINTMENT_SLOTS_SEED: list[dict[str, object]] = [
    {
        "slot_id": "SLOT-001",
        "specialty": "Urgencias / Triaje",
        "doctor_name": "Dr. Ricardo Peña",
        "slot_datetime": "2026-12-10T11:30:00",
        "min_priority": "CRITICA",
    },
    {
        "slot_id": "SLOT-002",
        "specialty": "Urgencias / Triaje",
        "doctor_name": "Dra. Sofía Bermúdez",
        "slot_datetime": "2026-12-10T12:00:00",
        "min_priority": "ALTA",
    },
    {
        "slot_id": "SLOT-003",
        "specialty": "Medicina Interna",
        "doctor_name": "Dra. Gabriela Salazar",
        "slot_datetime": "2026-12-10T14:00:00",
        "min_priority": "ALTA",
    },
    {
        "slot_id": "SLOT-004",
        "specialty": "Medicina Interna",
        "doctor_name": "Dra. Gabriela Salazar",
        "slot_datetime": "2026-12-11T09:00:00",
        "min_priority": "MEDIA",
    },
    {
        "slot_id": "SLOT-005",
        "specialty": "Medicina Interna",
        "doctor_name": "Dr. Álvaro Castro",
        "slot_datetime": "2026-12-14T10:30:00",
        "min_priority": "BAJA",
    },
    {
        "slot_id": "SLOT-006",
        "specialty": "Medicina General",
        "doctor_name": "Dra. Mariana Delgado",
        "slot_datetime": "2026-12-10T15:00:00",
        "min_priority": "ALTA",
    },
    {
        "slot_id": "SLOT-007",
        "specialty": "Medicina General",
        "doctor_name": "Dra. Mariana Delgado",
        "slot_datetime": "2026-12-11T10:30:00",
        "min_priority": "MEDIA",
    },
    {
        "slot_id": "SLOT-008",
        "specialty": "Medicina General",
        "doctor_name": "Dr. Esteban Ríos",
        "slot_datetime": "2026-12-15T11:00:00",
        "min_priority": "BAJA",
    },
    {
        "slot_id": "SLOT-009",
        "specialty": "Cardiología",
        "doctor_name": "Dr. Fernando Quintero",
        "slot_datetime": "2026-12-10T16:00:00",
        "min_priority": "ALTA",
    },
    {
        "slot_id": "SLOT-010",
        "specialty": "Cardiología",
        "doctor_name": "Dr. Fernando Quintero",
        "slot_datetime": "2026-12-12T08:30:00",
        "min_priority": "MEDIA",
    },
    {
        "slot_id": "SLOT-011",
        "specialty": "Neumología",
        "doctor_name": "Dr. Héctor Medina",
        "slot_datetime": "2026-12-11T14:00:00",
        "min_priority": "MEDIA",
    },
    {
        "slot_id": "SLOT-012",
        "specialty": "Endocrinología",
        "doctor_name": "Dra. Patricia Navarro",
        "slot_datetime": "2026-12-14T09:00:00",
        "min_priority": "BAJA",
    },
]


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resuelve la ruta efectiva de SQLite a partir del argumento o `CLINICA_DB_PATH`."""
    if db_path is not None:
        return Path(db_path).expanduser().resolve()
    env_path = os.getenv("CLINICA_DB_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return DEFAULT_DB_PATH


def seed_database(db_path: str | Path | None = None, *, reset: bool = True) -> Path:
    """Crea el esquema SQLite y carga los datos sintéticos de la clínica."""
    target_path = resolve_db_path(db_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    if reset and target_path.exists():
        target_path.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    with closing(sqlite3.connect(target_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(schema_sql)

        conn.executemany(
            """
            INSERT OR REPLACE INTO patients (
                patient_id, full_name, national_id, age, sex,
                height_cm, weight_kg, blood_type,
                allergies_json, chronic_conditions_json, active_meds_json,
                emergency_contact, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    p["patient_id"],
                    p["full_name"],
                    p["national_id"],
                    p["age"],
                    p["sex"],
                    p["height_cm"],
                    p["weight_kg"],
                    p["blood_type"],
                    json.dumps(p["allergies"], ensure_ascii=False),
                    json.dumps(p["chronic_conditions"], ensure_ascii=False),
                    json.dumps(p["active_meds"], ensure_ascii=False),
                    p["emergency_contact"],
                    p["created_at"],
                )
                for p in PATIENTS_SEED
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO medical_records (
                record_id, patient_id, visit_date, specialty,
                diagnosis_summary, treating_doctor, soap_json,
                validated_by_doctor, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["record_id"],
                    r["patient_id"],
                    r["visit_date"],
                    r["specialty"],
                    r["diagnosis_summary"],
                    r["treating_doctor"],
                    json.dumps(r["soap"], ensure_ascii=False),
                    r["validated_by_doctor"],
                    r["created_at"],
                )
                for r in MEDICAL_RECORDS_SEED
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO pharmacy_inventory (
                med_id, generic_name, brand_name, active_ingredient,
                therapeutic_class, strength, form, stock_qty,
                requires_prescription, allergy_tags_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    m["med_id"],
                    m["generic_name"],
                    m["brand_name"],
                    m["active_ingredient"],
                    m["therapeutic_class"],
                    m["strength"],
                    m["form"],
                    m["stock_qty"],
                    m["requires_prescription"],
                    json.dumps(m["allergy_tags"], ensure_ascii=False),
                )
                for m in PHARMACY_SEED
            ],
        )

        conn.executemany(
            """
            INSERT OR REPLACE INTO appointment_slots (
                slot_id, specialty, doctor_name, slot_datetime, min_priority, is_booked
            ) VALUES (?, ?, ?, ?, ?, 0)
            """,
            [
                (
                    s["slot_id"],
                    s["specialty"],
                    s["doctor_name"],
                    s["slot_datetime"],
                    s["min_priority"],
                )
                for s in APPOINTMENT_SLOTS_SEED
            ],
        )
        conn.commit()

    return target_path


if __name__ == "__main__":
    created = seed_database(reset=True)
    print(
        f"[clinica-db] Base de datos inicializada en: {created}\n"
        f"  - Pacientes: {len(PATIENTS_SEED)}\n"
        f"  - Registros médicos históricos: {len(MEDICAL_RECORDS_SEED)}\n"
        f"  - Medicamentos en farmacia: {len(PHARMACY_SEED)}\n"
        f"  - Horarios de citas disponibles: {len(APPOINTMENT_SLOTS_SEED)}"
    )

"""Verificación determinista de alergias e interacciones medicamentosas.

Cada regla apunta a la sección de la ficha técnica oficial (CIMA-AEMPS) incluida en
`knowledge_base/sources/cima/` que la respalda; `tests/unit/test_interactions.py` comprueba
que ese texto existe. El LLM solo explica la alerta: nunca decide si la hay.

La lista cubre los fármacos de la farmacia y los de los pacientes sintéticos. Que no haya
alerta NO significa que la combinación sea segura, y la respuesta lo dice de forma explícita.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Literal

Severity = Literal["ALTA", "MODERADA"]

# fármaco canónico -> (nombres o marcas con que aparece en récipes, grupos)
DRUGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "amoxicilina": (("amoxicilina", "amoxal"), ("penicilina", "betalactamico")),
    "amoxicilina_clavulanico": (("clavulanico", "augmentine", "augmentin"), ("penicilina", "betalactamico", "amoxicilina")),
    "cefalexina": (("cefalexina",), ("cefalosporina", "betalactamico")),
    "azitromicina": (("azitromicina",), ("macrolido",)),
    "claritromicina": (("claritromicina",), ("macrolido",)),
    "ibuprofeno": (("ibuprofeno",), ("aine",)),
    "naproxeno": (("naproxeno",), ("aine",)),
    "acido_acetilsalicilico": (("aspirina", "acetilsalicilico", "adiro"), ("aine",)),
    "metamizol": (("metamizol", "dipirona", "novalgina"), ("pirazolona",)),
    "paracetamol": (("paracetamol", "acetaminofen"), ()),
    "losartan": (("losartan",), ("ara2",)),
    "enalapril": (("enalapril",), ("ieca",)),
    "captopril": (("captopril",), ("ieca",)),
    "amlodipino": (("amlodipino",), ()),
    "bisoprolol": (("bisoprolol",), ("betabloqueante",)),
    "metformina": (("metformina", "glucofage"), ()),
    "glibenclamida": (("glibenclamida",), ("sulfonilurea",)),
    "atorvastatina": (("atorvastatina",), ("estatina",)),
    "omeprazol": (("omeprazol",), ("ibp",)),
    "salbutamol": (("salbutamol",), ()),
    "budesonida": (("budesonida",), ()),
    "loratadina": (("loratadina",), ()),
    "cetirizina": (("cetirizina",), ()),
    "sulfato_ferroso": (("sulfato ferroso", "hierro oral"), ("hierro",)),
    "acido_folico": (("acido folico",), ()),
    "levotiroxina": (("levotiroxina", "eutirox"), ()),
    "warfarina": (("warfarina",), ("anticoagulante",)),
}

DISPLAY = {
    "amoxicilina_clavulanico": "amoxicilina-ácido clavulánico", "acido_acetilsalicilico": "aspirina",
    "sulfato_ferroso": "sulfato ferroso", "acido_folico": "ácido fólico", "losartan": "losartán",
    "metamizol": "metamizol (dipirona)",
}

_TITLES = {
    "amoxicilina": "Amoxicilina", "amoxicilina_clavulanico": "Amoxicilina-Ácido clavulánico",
    "azitromicina": "Azitromicina", "claritromicina": "Claritromicina", "cefalexina": "Cefalexina",
    "ibuprofeno": "Ibuprofeno", "naproxeno": "Naproxeno", "losartan": "Losartán", "enalapril": "Enalapril",
    "captopril": "Captopril", "metformina": "Metformina", "glibenclamida": "Glibenclamida",
    "atorvastatina": "Atorvastatina", "omeprazol": "Omeprazol", "sulfato_ferroso": "Sulfato ferroso",
    "levotiroxina": "Levotiroxina", "warfarina": "Warfarina", "bisoprolol": "Bisoprolol",
    "acido_acetilsalicilico": "Ácido acetilsalicílico (aspirina)", "metamizol": "Metamizol (dipirona)",
    "amlodipino": "Amlodipino",
}


@dataclass(frozen=True, slots=True)
class Rule:
    a: str  # fármaco o "@grupo"
    b: str
    severity: Severity
    effect: str
    doc: str  # ficha CIMA que lo respalda
    section: str
    evidence: str  # expresión que debe aparecer en esa sección (verificada por test)


RULES: tuple[Rule, ...] = (
    Rule("warfarina", "ibuprofeno", "ALTA", "aumenta el riesgo de sangrado", "ibuprofeno", "4.5", r"warfarina"),
    Rule("warfarina", "naproxeno", "ALTA", "aumenta el riesgo de sangrado", "naproxeno", "4.4", r"dicumar[ií]nicos"),
    Rule("warfarina", "acido_acetilsalicilico", "ALTA", "aumenta el riesgo de sangrado", "warfarina", "4.5", r"acetilsalic[ií]lico|salicilatos"),
    Rule("warfarina", "claritromicina", "ALTA", "puede subir el INR y causar hemorragia grave", "claritromicina", "4.4", r"hemorragia grave"),
    Rule("warfarina", "azitromicina", "ALTA", "puede potenciar el efecto anticoagulante; exige vigilar el INR", "azitromicina", "4.5", r"[Ww]arfarina"),
    Rule("warfarina", "amoxicilina", "MODERADA", "puede prolongar el tiempo de protrombina; exige vigilar el INR", "amoxicilina", "4.4", r"tiempo de protrombina"),
    Rule("warfarina", "omeprazol", "MODERADA", "puede potenciar el efecto anticoagulante", "warfarina", "4.5", r"omeprazol"),
    Rule("warfarina", "levotiroxina", "MODERADA", "puede potenciar el efecto anticoagulante", "warfarina", "4.5", r"levotiroxina"),
    Rule("warfarina", "paracetamol", "MODERADA", "puede potenciar el efecto anticoagulante; conviene vigilar el INR", "warfarina", "4.5", r"paracetamol"),
    Rule("warfarina", "metamizol", "MODERADA", "puede interaccionar con los anticoagulantes orales", "metamizol", "4.5", r"anticoagulantes orales"),
    Rule("enalapril", "@aine", "MODERADA", "puede reducir el efecto antihipertensivo y dañar la función renal", "enalapril", "4.5", r"antiinflamatorios no esteroideos"),
    Rule("captopril", "@aine", "MODERADA", "puede reducir el efecto antihipertensivo y dañar la función renal", "captopril", "4.5", r"[Aa]ntiinflamatorios no esteroideos"),
    Rule("losartan", "@aine", "MODERADA", "puede reducir el efecto antihipertensivo y dañar la función renal", "losartan", "4.5", r"AINEs"),
    Rule("bisoprolol", "@aine", "MODERADA", "puede reducir el efecto hipotensor", "bisoprolol", "4.5", r"antiinflamatorios no esteroideos"),
    Rule("metformina", "@aine", "MODERADA", "puede afectar la función renal y aumentar el riesgo de acidosis láctica", "metformina", "4.4", r"AINEs"),
    Rule("@aine", "@aine", "ALTA", "aumenta el riesgo de úlcera y sangrado digestivo", "ibuprofeno", "4.4", r"acetilsalic[ií]lico"),
    Rule("claritromicina", "atorvastatina", "ALTA", "aumenta la atorvastatina en sangre y el riesgo de daño muscular", "atorvastatina", "4.4", r"claritromicina"),
    Rule("claritromicina", "amlodipino", "MODERADA", "aumenta el amlodipino en sangre y puede causar hipotensión", "amlodipino", "4.5", r"claritromicina"),
    Rule("claritromicina", "glibenclamida", "ALTA", "puede causar hipoglucemia significativa", "claritromicina", "4.4", r"hipoglucemia significativa"),
    Rule("glibenclamida", "bisoprolol", "MODERADA", "puede potenciar la hipoglucemia", "glibenclamida", "4.5", r"betabloqueantes"),
    Rule("glibenclamida", "@ieca", "MODERADA", "puede potenciar la hipoglucemia", "glibenclamida", "4.5", r"inhibidores del ECA"),
    Rule("levotiroxina", "sulfato_ferroso", "MODERADA", "el hierro reduce la absorción de la levotiroxina; deben separarse las tomas", "levotiroxina", "4.5", r"hierro"),
    Rule("levotiroxina", "omeprazol", "MODERADA", "puede reducir la absorción de la levotiroxina", "levotiroxina", "4.5", r"bomba de protones"),
)

# alergia registrada -> grupos o fármacos a evitar, con su respaldo
ALLERGY_GROUPS: dict[str, tuple[str, ...]] = {
    "penicilina": ("penicilina",), "amoxicilina": ("penicilina",), "betalactamico": ("betalactamico",),
    "aine": ("aine",), "aines": ("aine",), "ibuprofeno": ("aine",), "naproxeno": ("aine",),
    "aspirina": ("aine",), "dipirona": ("pirazolona",), "metamizol": ("pirazolona",),
    "macrolido": ("macrolido",), "macrolidos": ("macrolido",), "cefalosporina": ("cefalosporina",),
    "sulfamidas": ("sulfonilurea",), "sulfas": ("sulfonilurea",),
}
_CAUTION_ONLY = {("penicilina", "cefalosporina"), ("amoxicilina", "cefalosporina")}

# condición registrada -> (grupo o fármaco, gravedad, efecto, ficha, sección, evidencia)
CONDITION_RULES: tuple[tuple[str, str, Severity, str, str, str, str], ...] = (
    (r"renal", "@aine", "ALTA", "puede empeorar la función renal", "ibuprofeno", "4.3", r"[Ii]nsuficiencia renal"),
    (r"renal", "metformina", "MODERADA", "exige vigilar la función renal por riesgo de acidosis láctica", "metformina", "4.4", r"función renal"),
    (r"ulcera|sangrado digestivo", "@aine", "ALTA", "puede provocar sangrado digestivo", "ibuprofeno", "4.3", r"[úÚu]lcera"),
    (r"embaraz", "@ieca", "ALTA", "está contraindicado en el segundo y tercer trimestre del embarazo", "enalapril", "4.3", r"embarazo"),
    (r"embaraz", "losartan", "ALTA", "está contraindicado en el segundo y tercer trimestre del embarazo", "losartan", "4.3", r"embarazo"),
    (r"embaraz", "atorvastatina", "ALTA", "está contraindicada en el embarazo", "atorvastatina", "4.3", r"embarazo"),
    (r"embaraz", "warfarina", "ALTA", "está contraindicada en el embarazo", "warfarina", "4.3", r"[Ee]mbarazo"),
    (r"embaraz", "@aine", "ALTA", "está contraindicado en el tercer trimestre del embarazo", "ibuprofeno", "4.3", r"gestación"),
    (r"asma.*grave", "bisoprolol", "ALTA", "está contraindicado en asma bronquial grave", "bisoprolol", "4.3", r"asma bronquial grave"),
)

NOT_EXHAUSTIVE_NOTICE = (
    "Que no aparezca una alerta no garantiza que la combinación sea segura: "
    "debe confirmarlo un médico o farmacéutico."
)


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def display_name(drug: str) -> str:
    return DISPLAY.get(drug, drug)


def find_drugs(text: str) -> list[str]:
    """Fármacos conocidos que aparecen en el texto, en orden de aparición."""
    plain = normalize(text)
    hits: list[tuple[int, str]] = []
    for drug, (names, _groups) in DRUGS.items():
        positions = [m.start() for n in names for m in re.finditer(rf"\b{re.escape(n)}", plain)]
        if positions:
            hits.append((min(positions), drug))
    found = [drug for _, drug in sorted(hits)]
    # "amoxicilina + ácido clavulánico" es un solo producto
    if "amoxicilina_clavulanico" in found and len(re.findall(r"amoxicilina", plain)) <= 1 and "amoxicilina" in found:
        found.remove("amoxicilina")
    return found


# Familias que un texto puede nombrar sin decir el fármaco -> representante con el que se comprueban
_FAMILIES = {
    r"cefalosporinas?": "cefalexina", r"penicilinas?": "amoxicilina", r"aines?|antiinflamatorios?": "ibuprofeno",
    r"macrolidos?": "azitromicina",
}
_ADVISED_AGAINST = re.compile(
    r"\?|\b(no|ni|nunca|sin|tampoco|evit\w+|alerg\w+|contraindic\w+|precaucion|riesgo|suspend\w+|nada de|consult\w+"
    r"|pregunt\w+|lo mismo|por si|uso de|suben?|aument\w+|tomaste|tomad[oa]|mas segur\w+ que)\b"
)


def suggested_drugs(reply: str) -> list[str]:
    """Fármacos que una respuesta propone: los nombra en una frase que no advierte ni pregunta por ellos."""
    found: list[str] = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n", re.sub(r"\[Fuente:[^\]]*\]", "", reply)):
        plain = normalize(sentence)
        if _ADVISED_AGAINST.search(plain):
            continue
        found += find_drugs(sentence)
        found += [drug for pattern, drug in _FAMILIES.items() if re.search(rf"\b(?:{pattern})\b", plain)]
    return list(dict.fromkeys(found))


_STOP = r"\b(?:no (?:lo |la )?tom\w+|dej\w+ de tomar|deja|suspend\w+|interrump\w+|descontinu\w+)"


def sentences_stopping(reply: str, active_meds: list[str]) -> list[tuple[str, str]]:
    """Frases que piden dejar un medicamento que la persona tiene indicado -> (frase, fármaco)."""
    names = {name: drug for med in active_meds for drug in find_drugs(med) for name in DRUGS[drug][0]}
    if not names:
        return []
    pattern = re.compile(rf"{_STOP} (?:(?:mas|el|la|tu|su|hoy) )*\W*({'|'.join(map(re.escape, names))})")
    out: list[tuple[str, str]] = []
    for sentence in re.split(r"(?<=[.!?;])\s+|\n", reply):
        plain = normalize(sentence)
        match = pattern.search(plain)
        # "No le digas que suspenda..." y "no tomes losartán extra" son consejos correctos
        if (
            match
            and not re.search(r"\b(no|nunca|ni|sin)\b", plain[: match.start()])
            and not re.match(r"\W*(extra|de mas|doble|dos)\b", plain[match.end():])
        ):
            out.append((sentence, display_name(names[match.group(1)])))
    return out


def _matches(selector: str, drug: str) -> bool:
    if selector.startswith("@"):
        return selector[1:] in DRUGS[drug][1]
    return selector == drug


def _citation(doc: str, section: str) -> str:
    return f"[Fuente: Ficha técnica {_TITLES[doc]} (CIMA), secc. {section}]"


@dataclass(frozen=True, slots=True)
class DrugAlert:
    kind: Literal["ALERGIA", "INTERACCION", "CONDICION"]
    severity: Severity
    drug: str
    against: str
    effect: str
    citation: str
    doc_id: str
    section: str

    def to_text(self) -> str:
        if self.kind == "ALERGIA":
            return f"ALERGIA ({self.severity}): {self.drug} {self.effect} por alergia registrada a {self.against}. {self.citation}"
        if self.kind == "CONDICION":
            return f"PRECAUCIÓN ({self.severity}): {self.drug} {self.effect}; condición registrada: {self.against}. {self.citation}"
        return f"INTERACCIÓN ({self.severity}): {self.drug} + {self.against}: {self.effect}. {self.citation}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"text": self.to_text()}


def _allergy_alerts(candidate: str, allergies: list[str]) -> list[DrugAlert]:
    groups = DRUGS[candidate][1]
    out: list[DrugAlert] = []
    for allergy in allergies:
        key = normalize(allergy)
        direct = candidate in find_drugs(allergy) or any(g in groups for g in ALLERGY_GROUPS.get(key, ()))
        caution = any((key, g) in _CAUTION_ONLY for g in groups)
        if not direct and not caution:
            continue
        severity: Severity = "MODERADA" if caution else "ALTA"
        effect = "requiere precaución" if caution else "no debe usarse"
        out.append(
            DrugAlert("ALERGIA", severity, display_name(candidate), allergy, effect,
                      _citation(candidate, "4.4" if candidate == "cefalexina" else "4.3"),
                      f"cima-{candidate}", "4.4" if candidate == "cefalexina" else "4.3")
        )
    out.sort(key=lambda al: al.severity != "ALTA")
    return out[:1]  # Una alerta por fármaco: varias alergias del mismo grupo son el mismo aviso


def check_drug_safety(
    candidates: list[str],
    *,
    active_meds: list[str],
    allergies: list[str],
    conditions: list[str],
) -> list[DrugAlert]:
    """Cruza los fármacos consultados con alergias, medicación activa, entre sí y condiciones."""
    active = [d for med in active_meds for d in find_drugs(med)]
    alerts: list[DrugAlert] = []
    seen: set[tuple[str, frozenset[str]]] = set()

    for idx, cand in enumerate(candidates):
        if cand not in DRUGS:
            continue
        if cand in _TITLES:
            alerts += _allergy_alerts(cand, allergies)
        for other in [d for d in active if d != cand] + candidates[:idx]:
            pair = ("ix", frozenset((cand, other)))
            if other == cand or pair in seen:
                continue
            for rule in RULES:
                if (_matches(rule.a, cand) and _matches(rule.b, other)) or (_matches(rule.b, cand) and _matches(rule.a, other)):
                    seen.add(pair)
                    if cand in active and other in active and rule.severity == "MODERADA":
                        break  # Combinación que el médico ya conoce: avisar cada vez tapa lo que se pregunta
                    alerts.append(
                        DrugAlert("INTERACCION", rule.severity, display_name(cand), display_name(other), rule.effect,
                                  _citation(rule.doc, rule.section), f"cima-{rule.doc}", rule.section)
                    )
                    break
        for pattern, selector, severity, effect, doc, section, _evidence in CONDITION_RULES:
            match = next((c for c in conditions if re.search(pattern, normalize(c))), None)
            if match and _matches(selector, cand):
                alerts.append(
                    DrugAlert("CONDICION", severity, display_name(cand), match, effect,
                              _citation(doc, section), f"cima-{doc}", section)
                )
    alerts.sort(key=lambda al: (al.severity != "ALTA", al.kind != "ALERGIA"))
    return alerts

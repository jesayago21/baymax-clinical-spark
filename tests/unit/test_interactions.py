"""Las alertas farmacológicas deben existir, citar una ficha real y no salirse de lo respaldado."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from apps.mcp_servers.clinica_db.interactions import (
    CONDITION_RULES,
    DRUGS,
    RULES,
    check_drug_safety,
    find_drugs,
)

CIMA = Path(__file__).resolve().parents[2] / "knowledge_base" / "sources" / "cima"


def _section(doc: str, section: str) -> str:
    text = (CIMA / f"{doc}.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(section)} .*?\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1) if m else ""


@pytest.mark.parametrize("rule", RULES, ids=lambda r: f"{r.a}+{r.b}")
def test_cada_interaccion_tiene_respaldo_en_la_ficha(rule) -> None:
    assert re.search(rule.evidence, _section(rule.doc, rule.section)), f"{rule.doc} {rule.section}"


@pytest.mark.parametrize("rule", CONDITION_RULES, ids=lambda r: f"{r[0]}+{r[1]}")
def test_cada_precaucion_tiene_respaldo_en_la_ficha(rule) -> None:
    _, _, _, _, doc, section, evidence = rule
    assert re.search(evidence, _section(doc, section)), f"{doc} {section}"


def test_todos_los_farmacos_tienen_ficha() -> None:
    for drug in DRUGS:
        assert (CIMA / f"{drug}.md").exists(), drug


def _check(candidate: str, **kw):
    base = {"active_meds": [], "allergies": [], "conditions": []} | kw
    return check_drug_safety(find_drugs(candidate), **base)


def test_alergia_a_un_aine_cubre_a_todo_el_grupo() -> None:
    # El detector anterior solo buscaba la palabra exacta y dejaba pasar el naproxeno
    alerts = _check("Naproxeno 500 mg", allergies=["ibuprofeno", "aines", "aspirina"])
    assert [a.kind for a in alerts] == ["ALERGIA"]
    assert alerts[0].severity == "ALTA"


def test_warfarina_con_claritromicina_es_alerta_alta() -> None:
    alerts = _check("claritromicina", active_meds=["warfarina 5 mg VO c/24h"])
    assert alerts[0].kind == "INTERACCION" and alerts[0].severity == "ALTA"


def test_medicamentos_de_un_mismo_recipe_se_cruzan_entre_si() -> None:
    alerts = _check("Ibuprofeno 400 mg y Naproxeno 500 mg")
    assert any(a.kind == "INTERACCION" for a in alerts)


def test_sin_riesgo_conocido_no_inventa_alertas() -> None:
    assert _check("paracetamol", active_meds=["losartan 50 mg"], allergies=["penicilina"]) == []


def test_revisa_los_farmacos_que_sugiere_el_modelo() -> None:
    from apps.mcp_servers.clinica_db.interactions import suggested_drugs

    assert suggested_drugs("La cefalosporina es la opción más adecuada para la garganta.") == ["cefalexina"]
    assert suggested_drugs("Puedes tomar naproxeno 250 mg.") == ["naproxeno"]
    assert suggested_drugs("No tomes ibuprofeno. ¿Has tomado aspirina? Evita los AINE.") == []
    # Nombrar la ficha que se cita no es sugerir el fármaco
    assert suggested_drugs("Pide cita hoy [Fuente: Ficha técnica Warfarina (CIMA), secc. 4.5].") == []

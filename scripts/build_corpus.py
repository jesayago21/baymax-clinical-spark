"""Construye `knowledge_base/sources/` desde fuentes oficiales y reescribe `manifest.json`.

Fuentes:
- CIMA (AEMPS): secciones clínicas de la ficha técnica de cada fármaco de la farmacia
  y de los que toman los pacientes sintéticos (API REST pública, texto plano por sección).
- MedlinePlus en español (NLM): resúmenes de temas de salud y páginas de pruebas de
  laboratorio. Son de dominio público. NO se usa la enciclopedia A.D.A.M. ni las
  monografías de ASHP, que tienen derechos reservados y prohíben el entrenamiento de IA.

Uso (requiere internet; el resultado queda versionado en el repo):
    python scripts/build_corpus.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = REPO_ROOT / "knowledge_base"
OUT_DIR = KB_DIR / "sources"
USER_AGENT = "clinical-rag-corpus-builder/2.0"

# (slug, nombre visible, número de registro CIMA)
DRUGS: list[tuple[str, str, str]] = [
    ("amoxicilina", "Amoxicilina", "62437"),
    ("amoxicilina_clavulanico", "Amoxicilina-Ácido clavulánico", "81482"),
    ("azitromicina", "Azitromicina", "65600"),
    ("claritromicina", "Claritromicina", "67639"),
    ("cefalexina", "Cefalexina", "51115"),
    ("ibuprofeno", "Ibuprofeno", "65250"),
    ("naproxeno", "Naproxeno", "68435"),
    ("paracetamol", "Paracetamol", "nombre:paracetamol normon 500"),
    ("losartan", "Losartán", "60913"),
    ("amlodipino", "Amlodipino", "65460"),
    ("enalapril", "Enalapril", "73300"),
    ("captopril", "Captopril", "62304"),
    ("metformina", "Metformina", "55211"),
    ("glibenclamida", "Glibenclamida", "48545"),
    ("atorvastatina", "Atorvastatina", "69536"),
    ("omeprazol", "Omeprazol", "63983"),
    ("salbutamol", "Salbutamol", "53010"),
    ("budesonida", "Budesonida", "59254"),
    ("loratadina", "Loratadina", "63696"),
    ("cetirizina", "Cetirizina", "66605"),
    ("sulfato_ferroso", "Sulfato ferroso", "52994"),
    ("acido_folico", "Ácido fólico", "86528"),
    ("levotiroxina", "Levotiroxina", "64012"),
    ("sales_rehidratacion", "Sales de rehidratación oral", "55838"),
    ("warfarina", "Warfarina", "63062"),
    ("bisoprolol", "Bisoprolol", "78903"),
    ("acido_acetilsalicilico", "Ácido acetilsalicílico (aspirina)", "62825"),
    ("metamizol", "Metamizol (dipirona)", "68116"),
]
CIMA_SECTIONS = ["4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.8", "4.9"]

# Slug de la página de MedlinePlus en español -> término de búsqueda del servicio web
TOPICS: dict[str, str] = {
    "highbloodpressure": "presión arterial alta", "lowbloodpressure": "presión arterial baja",
    "diabetestype2": "diabetes tipo 2", "prediabetes": "prediabetes",
    "hypoglycemia": "hipoglucemia", "hyperglycemia": "hiperglucemia",
    "diabetescomplications": "complicaciones de la diabetes",
    "anemia": "anemia", "iron": "hierro", "migraine": "migraña", "headache": "dolor de cabeza",
    "gerd": "reflujo gastroesofágico", "indigestion": "indigestión", "pepticulcer": "úlcera péptica",
    "gastrointestinalbleeding": "hemorragia gastrointestinal", "dengue": "dengue", "fever": "fiebre",
    "cholesterol": "colesterol", "triglycerides": "triglicéridos", "statins": "estatinas",
    "chronickidneydisease": "enfermedad renal crónica", "asthma": "asma",
    "atrialfibrillation": "fibrilación auricular", "bloodthinners": "anticoagulantes",
    "hypothyroidism": "hipotiroidismo", "sorethroat": "dolor de garganta",
    "streptococcalinfections": "infecciones por estreptococos", "commoncold": "resfrío común",
    "flu": "gripe", "pneumonia": "neumonía", "acutebronchitis": "bronquitis aguda", "cough": "tos",
    "heartattack": "ataque al corazón", "chestpain": "dolor en el pecho",
    "stroke": "accidente cerebrovascular", "allergy": "alergia", "anaphylaxis": "anafilaxia",
    "drugreactions": "reacciones a las medicinas", "fainting": "desmayo",
    "dehydration": "deshidratación", "diarrhea": "diarrea", "gastroenteritis": "gastroenteritis",
    "urinarytractinfections": "infecciones urinarias", "dizzinessandvertigo": "mareos y vértigo",
    "backpain": "dolor de espalda", "anxiety": "ansiedad", "depression": "depresión",
    "insomnia": "insomnio", "pregnancyandmedicines": "embarazo y medicinas",
    "medicines": "medicinas", "painrelievers": "analgésicos", "antibioticresistance": "resistencia a los antibióticos",
    "steatoticliverdisease": "enfermedad del hígado graso", "potassium": "potasio",
    "breathingproblems": "problemas respiratorios", "appendicitis": "apendicitis",
    "abdominalpain": "dolor abdominal", "obesity": "obesidad", "hives": "urticaria",
    "kidneystones": "cálculos renales", "covid19coronavirusdisease2019": "COVID-19",
    "plateletdisorders": "trastornos de las plaquetas", "suicide": "suicidio", "fatigue": "fatiga",
}

LAB_TESTS: dict[str, str] = {
    "analisis-de-hemoglobina": "Análisis de hemoglobina",
    "hematocrito": "Hematocrito",
    "conteo-sanguineo-completo": "Conteo sanguíneo completo",
    "conteo-de-globulos-blancos": "Conteo de glóbulos blancos",
    "pruebas-de-plaquetas": "Pruebas de plaquetas",
    "prueba-de-glucosa-en-la-sangre": "Prueba de glucosa en la sangre",
    "prueba-de-hemoglobina-a1c": "Prueba de hemoglobina A1C",
    "prueba-de-creatinina": "Prueba de creatinina",
    "pruebas-de-tasa-de-filtracion-glomerular-estimada-tfge-y-tfg": "Tasa de filtración glomerular",
    "prueba-de-sangre-de-alt": "Prueba de sangre de ALT",
    "prueba-de-ast": "Prueba de AST",
    "niveles-de-colesterol": "Niveles de colesterol",
    "prueba-de-trigliceridos": "Prueba de triglicéridos",
    "prueba-de-sodio-en-la-sangre": "Prueba de sodio en la sangre",
    "prueba-de-potasio-en-sangre": "Prueba de potasio en sangre",
    "prueba-de-tiempo-de-protrombina-e-inr-tpinr": "Tiempo de protrombina e INR",
    "prueba-de-tsh": "Prueba de TSH",
    "prueba-de-sangre-de-ferritina": "Prueba de ferritina",
    "pruebas-de-hierro": "Pruebas de hierro",
    "prueba-de-troponina": "Prueba de troponina",
    "formula-leucocitaria": "Fórmula leucocitaria",
}


def fetch(url: str, accept: str = "*/*", tries: int = 3) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:  # noqa: S310
                return resp.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("inalcanzable")


def clean(text: str) -> str:
    text = html.unescape(text).replace(" ", " ").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +([.,;:])", r"\1", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def html_to_text(fragment: str) -> str:
    fragment = html.unescape(fragment)
    fragment = re.sub(r"<li[^>]*>\s*", "\n- ", fragment)
    fragment = re.sub(r"</(p|ul|ol|div|h\d)>", "\n", fragment)
    fragment = re.sub(r"<[^>]+>", "", fragment)
    return clean(fragment)


def question_sections(summary_html: str) -> list[tuple[str, str]]:
    """Separa el resumen por sus subtítulos en forma de pregunta ("¿Cuáles son los síntomas?")."""
    flat = re.sub(r"</?span[^>]*>", "", summary_html)
    parts = re.split(r"(?:^|(?<=>))\s*(¿[^?<]{4,140}\?)\s*(?=<(?:p|ul|ol))", flat)
    sections = [("Resumen", parts[0])] + list(zip(parts[1::2], parts[2::2], strict=True))
    out = []
    for heading, body in sections:
        text = html_to_text(body)
        text = re.sub(r"\n(NIH|Institutos? Nacional|Centros para el Control)[^\n]*$", "", text).strip()
        if len(text.split()) >= 6:
            out.append((html_to_text(heading), text))
    return out


def write_doc(rel: str, title: str, sections: list[tuple[str, str]]) -> int:
    body = [f"# {title}", ""]
    for heading, text in sections:
        body += [f"## {heading}", "", text, ""]
    path = KB_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="utf-8", newline="\n")
    return sum(len(t.split()) for _, t in sections)


def build_cima(today: str) -> list[dict[str, object]]:
    docs = []
    for slug, name, ref in DRUGS:
        if ref.startswith("nombre:"):
            q = urllib.parse.quote(ref.split(":", 1)[1])
            found = json.loads(fetch(f"https://cima.aemps.es/cima/rest/medicamentos?nombre={q}&comerc=1"))
            ref = str(found["resultados"][0]["nregistro"])
        info = json.loads(fetch(f"https://cima.aemps.es/cima/rest/medicamento?nregistro={ref}"))
        titles = {
            s["seccion"]: s["titulo"]
            for s in json.loads(fetch(f"https://cima.aemps.es/cima/rest/docSegmentado/secciones/1?nregistro={ref}"))
        }
        sections = []
        for sec in CIMA_SECTIONS:
            if sec not in titles:
                continue
            raw = fetch(
                f"https://cima.aemps.es/cima/rest/docSegmentado/contenido/1?nregistro={ref}&seccion={sec}",
                accept="text/plain",
            )
            text = clean(raw)
            if len(text.split()) >= 4:
                sections.append((f"{sec} {titles[sec]}", text))
        rel = f"sources/cima/{slug}.md"
        title = f"Ficha técnica {name} (CIMA)"
        words = write_doc(rel, title, sections)
        print(f"  CIMA {name:38} {info['nombre'][:48]:50} secciones={len(sections)} palabras={words}")
        docs.append(
            {
                "doc_id": f"cima-{slug}", "path": rel, "title": title, "specialty": "Farmacología",
                "source_org": "AEMPS - CIMA", "product": info["nombre"], "nregistro": ref,
                "url": f"https://cima.aemps.es/cima/dochtml/ft/{ref}/FT_{ref}.html",
                "license": "Información pública AEMPS; citar la fuente", "retrieved": today,
                "year": int(today[:4]), "locator": "heading_number",
            }
        )
        time.sleep(0.3)
    return docs


def build_topics(today: str) -> list[dict[str, object]]:
    docs, missing = [], []
    for slug, term in TOPICS.items():
        url = "https://wsearch.nlm.nih.gov/ws/query?" + urllib.parse.urlencode(
            {"db": "healthTopicsSpanish", "term": term, "retmax": 30}
        )
        root = ET.fromstring(fetch(url))
        hit = next((d for d in root.iter("document") if d.get("url", "").endswith(f"/spanish/{slug}.html")), None)
        time.sleep(0.8)
        if hit is None:
            missing.append((slug, [d.get("url", "").rsplit("/", 1)[-1] for d in list(root.iter("document"))[:5]]))
            continue
        fields = {c.get("name"): (c.text or "") for c in hit.iter("content")}
        name = html_to_text(fields["title"])
        summary = html.unescape(fields["FullSummary"])
        sections = question_sections(summary)
        rel = f"sources/medlineplus/{slug}.md"
        words = write_doc(rel, f"MedlinePlus: {name}", sections)
        print(f"  MedlinePlus {name[:50]:52} secciones={len(sections)} palabras={words}")
        docs.append(
            {
                "doc_id": f"mplus-{slug}", "path": rel, "title": f"MedlinePlus: {name}",
                "specialty": "Educación al paciente", "source_org": "MedlinePlus, Biblioteca Nacional de Medicina (NLM)",
                "url": hit.get("url"), "license": "Dominio público (resumen de tema de salud)",
                "retrieved": today, "year": int(today[:4]), "locator": "section_index",
            }
        )
    for slug, seen in missing:
        print(f"  [FALTA] {slug}: primeros resultados {seen}")
    return docs


def build_labs(today: str) -> list[dict[str, object]]:
    docs = []
    for slug, name in LAB_TESTS.items():
        url = f"https://medlineplus.gov/spanish/pruebas-de-laboratorio/{slug}/"
        page = fetch(url)
        article = page[page.find("<article") : page.find("</article>")]
        sections = []
        for block in re.findall(r'<div class="mp-content">(.*?)</section>', article, flags=re.S):
            m = re.search(r"<h2[^>]*>(.*?)</h2>(.*)", block, flags=re.S)
            if not m:
                continue
            heading, text = html_to_text(m.group(1)), html_to_text(m.group(2))
            if heading.lower().startswith(("referencias", "bibliograf")) or len(text.split()) < 8:
                continue
            sections.append((heading, text))
        rel = f"sources/medlineplus_lab/{slug}.md"
        words = write_doc(rel, f"MedlinePlus: {name}", sections)
        print(f"  Laboratorio {name:42} secciones={len(sections)} palabras={words}")
        docs.append(
            {
                "doc_id": f"lab-{slug}", "path": rel, "title": f"MedlinePlus: {name}",
                "specialty": "Laboratorio", "source_org": "MedlinePlus, Biblioteca Nacional de Medicina (NLM)",
                "url": url, "license": "Dominio público (información de pruebas médicas)",
                "retrieved": today, "year": int(today[:4]), "locator": "section_index",
            }
        )
        time.sleep(0.8)
    return docs


LOCAL_DOCS = [
    ("gpc-triaje-01", "clinical_guidelines/triaje_manchester_red_flags.md", "Protocolo interno de triaje y signos de alarma", "Urgencias / Triaje"),
    ("gpc-hta-02", "clinical_guidelines/hipertension_arterial_ops.md", "Protocolo interno de hipertensión arterial", "Medicina Interna / Cardiología"),
    ("gpc-dm2-03", "clinical_guidelines/diabetes_mellitus_tipo2.md", "Protocolo interno de diabetes tipo 2", "Endocrinología / Medicina Interna"),
    ("gpc-ira-04", "clinical_guidelines/infecciones_respiratorias_alergia_penicilina.md", "Protocolo interno de infecciones respiratorias y alergia a penicilina", "Medicina General / Neumología"),
    ("pharm-seg-05", "pharmacology/seguridad_farmacologica_interacciones.md", "Protocolo interno de seguridad farmacológica", "Farmacología Clínica"),
]


def main() -> None:
    today = date.today().isoformat()
    documents: list[dict[str, object]] = [
        {
            "doc_id": d, "path": p, "title": t, "specialty": s,
            # Son textos docentes del equipo: no se atribuyen a OMS/OPS porque no citan un documento verificable.
            "source_org": "Clínica (protocolo docente interno, pendiente de revisión médica)",
            "license": "Propio del proyecto", "year": 2025, "locator": "section_index",
        }
        for d, p, t, s in LOCAL_DOCS
    ]
    only = set(sys.argv[1:])
    previous = json.loads((KB_DIR / "manifest.json").read_text(encoding="utf-8"))["documents"]
    for name, prefix, builder in (("cima", "cima-", build_cima), ("topics", "mplus-", build_topics), ("labs", "lab-", build_labs)):
        if only and name not in only:
            documents += [d for d in previous if str(d["doc_id"]).startswith(prefix)]
        else:
            documents += builder(today)
    manifest = {"version": "2.0.0", "language": "es", "documents": documents}
    (KB_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[build_corpus] {len(documents)} documentos en el manifiesto.")


if __name__ == "__main__":
    main()

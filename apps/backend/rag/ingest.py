"""Ingesta de la base de conocimientos clínica hacia Qdrant + índice léxico BM25.

Soporta archivos Markdown (`.md`) y PDF (`.pdf`, vía PyMuPDF) dentro de `knowledge_base/`,
preservando encabezados de sección, número de página y metadatos de `manifest.json`.

Uso en el DGX Spark (modo híbrido completo con bge-m3 + Qdrant):
    uv run python -m apps.backend.rag.ingest

Uso ligero (solo índice léxico local para pruebas sin Qdrant/GPU):
    python -m apps.backend.rag.ingest --lexical-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEFAULT_KB_DIR = _REPO_ROOT / "knowledge_base"
DEFAULT_CHUNKS_PATH = _REPO_ROOT / "data" / "rag_chunks.json"
DEFAULT_COLLECTION = "clinical_kb"

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$")


def _load_manifest(kb_dir: Path) -> dict[str, dict[str, Any]]:
    manifest_path = kb_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_rel_path: dict[str, dict[str, Any]] = {}
    for entry in data.get("documents", []):
        rel = str(entry.get("path", "")).replace("\\", "/")
        if rel:
            by_rel_path[rel] = entry
    return by_rel_path


_SENTENCE_RE = re.compile(r"(?<=[.;:!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\-\d])|\n+")


def _split_sentences_with_overlap(text: str, max_words: int = 170, overlap: int = 25) -> list[str]:
    """Agrupa oraciones completas hasta `max_words`, repitiendo el final del trozo anterior."""
    units: list[str] = []
    for sentence in _SENTENCE_RE.split(text):
        words = sentence.split()
        for start in range(0, len(words), max_words):
            units.append(" ".join(words[start : start + max_words]))
    chunks: list[str] = []
    current: list[str] = []
    for unit in (u for u in units if u):
        if current and sum(len(u.split()) for u in current) + len(unit.split()) > max_words:
            chunks.append(" ".join(current))
            tail = current[-1]
            current = [tail] if len(tail.split()) <= overlap else []
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    # Evita un último trozo diminuto sin contexto propio
    if len(chunks) > 1 and len(chunks[-1].split()) < 20:
        last = chunks.pop()
        chunks[-1] = f"{chunks[-1]} {last}"
    return chunks


def _locator(meta: dict[str, Any], heading: str, section_idx: int) -> tuple[str, str]:
    """Devuelve `(número, texto)` de la sección: "4.3" en fichas CIMA, correlativo en el resto."""
    if meta.get("locator") == "heading_number":
        m = re.match(r"(\d+(?:\.\d+)*)\s+(.*)", heading)
        if m:
            return m.group(1), m.group(2)
    return str(section_idx), heading


def make_citation(title: str, locator: str) -> str:
    return f"[Fuente: {title}, {locator}]"


def chunk_markdown(
    file_path: Path,
    meta: dict[str, Any],
    *,
    max_words: int = 170,
    overlap: int = 25,
) -> list[dict[str, Any]]:
    """Trocea un Markdown por secciones; la cita apunta a la sección real del documento."""
    title = str(meta.get("title") or file_path.stem)
    sections: list[tuple[str, list[str]]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        m = _HEADING_RE.match(line.strip())
        if m and len(m.group(1)) == 1:
            continue  # El H1 es el título del documento, no una sección citable
        if m:
            sections.append((m.group(2).strip(), []))
        elif sections:
            sections[-1][1].append(line)
        elif line.strip():
            sections.append(("Introducción", [line]))

    chunks: list[dict[str, Any]] = []
    for section_idx, (heading, body_lines) in enumerate(sections, start=1):
        number, section_title = _locator(meta, heading, section_idx)
        body = "\n".join(body_lines).strip()
        for piece in _split_sentences_with_overlap(body, max_words=max_words, overlap=overlap):
            chunks.append(
                _make_chunk(
                    meta, file_path, title, section_title, section_idx, f"secc. {number}",
                    piece, f"{number}:{len(chunks) + 1}",
                )
            )
    return chunks


def _make_chunk(
    meta: dict[str, Any], file_path: Path, title: str, section: str, page: int,
    locator: str, text: str, suffix: str,
) -> dict[str, Any]:
    raw_id = f"{meta.get('doc_id', file_path.stem)}:{suffix}"
    return {
        "id": int(hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12], 16),
        "chunk_key": raw_id,
        "doc_id": str(meta.get("doc_id") or file_path.stem),
        "title": title,
        "specialty": str(meta.get("specialty") or "Medicina General"),
        "source_org": str(meta.get("source_org") or "Base Clínica Local"),
        "url": str(meta.get("url") or ""),
        "year": int(meta.get("year") or 2025),
        "section": section,
        "page": page,
        "locator": locator,
        "citation": make_citation(title, locator),
        "text": text,
    }


def index_text(chunk: dict[str, Any]) -> str:
    """Texto que se indexa (léxico y denso): incluye título y sección para dar contexto."""
    return f"{chunk['title']} · {chunk['section']}. {chunk['text']}"


def chunk_pdf(
    file_path: Path,
    meta: dict[str, Any],
    *,
    max_words: int = 170,
    overlap: int = 25,
) -> list[dict[str, Any]]:
    """Trocea un archivo PDF página por página usando PyMuPDF (`fitz`)."""
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        return []

    title = str(meta.get("title") or file_path.stem)
    chunks: list[dict[str, Any]] = []
    with fitz.open(file_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = " ".join(page.get_text("text").split())
            for piece in _split_sentences_with_overlap(text, max_words=max_words, overlap=overlap):
                chunks.append(
                    _make_chunk(
                        meta, file_path, title, f"Página {page_num}", page_num,
                        f"pág. {page_num}", piece, f"p{page_num}:{len(chunks) + 1}",
                    )
                )
    return chunks


def collect_chunks(kb_dir: Path = DEFAULT_KB_DIR) -> list[dict[str, Any]]:
    """Recorre `knowledge_base/` y devuelve todos los chunks con metadatos."""
    manifest = _load_manifest(kb_dir)
    all_chunks: list[dict[str, Any]] = []

    for path in sorted(kb_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in (".md", ".pdf"):
            continue
        rel = path.relative_to(kb_dir).as_posix()
        meta = manifest.get(
            rel,
            {
                "doc_id": path.stem,
                "title": path.stem.replace("_", " ").title(),
                "specialty": "Medicina General",
                "source_org": "Base Clínica Local",
                "year": 2025,
            },
        )
        if suffix == ".md":
            all_chunks.extend(chunk_markdown(path, meta))
        elif suffix == ".pdf":
            all_chunks.extend(chunk_pdf(path, meta))

    return all_chunks


def index_into_qdrant(
    chunks: list[dict[str, Any]],
    *,
    qdrant_url: str | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model_path: str | None = None,
) -> int:
    """Genera embeddings `bge-m3` y los sube a Qdrant en el DGX Spark."""
    from qdrant_client import QdrantClient  # type: ignore[import-not-found]
    from qdrant_client.models import Distance, PointStruct, VectorParams  # type: ignore[import-not-found]
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    url = qdrant_url or os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    model_path = embedding_model_path or os.getenv(
        "EMBEDDING_MODEL_PATH",
        str(Path.home() / "models" / "embeddings" / "bge-m3"),
    )
    if not Path(model_path).exists():
        model_path = "BAAI/bge-m3"

    embedder = SentenceTransformer(model_path)
    embedder.max_seq_length = 512  # Los fragmentos no superan ~300 tokens
    vectors = embedder.encode(
        [index_text(c) for c in chunks],
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=len(chunks) > 200,
    )
    dim = int(vectors.shape[1])

    client = QdrantClient(url=url, timeout=30)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=chunk["id"],
            vector=vec.tolist(),
            payload=chunk,
        )
        for chunk, vec in zip(chunks, vectors, strict=True)
    ]
    for start in range(0, len(points), 128):
        client.upsert(collection_name=collection_name, points=points[start : start + 128])
    return len(points)


def run_ingestion(
    *,
    kb_dir: Path = DEFAULT_KB_DIR,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
    lexical_only: bool = False,
) -> dict[str, Any]:
    """Ejecuta la ingesta completa (chunks locales + Qdrant si está disponible)."""
    chunks = collect_chunks(kb_dir)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    qdrant_indexed = 0
    qdrant_status = "skipped_lexical_only"
    if not lexical_only and chunks:
        try:
            qdrant_indexed = index_into_qdrant(chunks)
            qdrant_status = "indexed"
        except Exception as exc:  # noqa: BLE001
            qdrant_status = f"unavailable_fallback_lexical ({exc.__class__.__name__}: {exc})"

    return {
        "total_chunks": len(chunks),
        "chunks_path": str(chunks_path),
        "qdrant_indexed": qdrant_indexed,
        "qdrant_status": qdrant_status,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta del RAG clínico Baymax.")
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Construye solo el índice léxico JSON/BM25 sin conectar a Qdrant.",
    )
    args = parser.parse_args()
    summary = run_ingestion(lexical_only=args.lexical_only)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

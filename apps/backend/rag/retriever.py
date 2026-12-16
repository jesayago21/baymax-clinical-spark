"""Recuperador clínico híbrido (Qdrant denso + BM25 léxico + RRF + bge-reranker-v2-m3).

Características clave:
- En el DGX Spark utiliza recuperación híbrida completa (Qdrant `bge-m3` + BM25 +
  Reciprocal Rank Fusion + `bge-reranker-v2-m3`).
- Si Qdrant o los modelos densos aún no están levantados (por ejemplo en pruebas
  locales sin GPU), degrada limpiamente a un motor BM25 puro calibrado.
- Calcula `needs_web_fallback` automáticamente cuando la confianza de recuperación
  es inferior al umbral mínimo, habilitando el respaldo de `medical-websearch` MCP.
- Envuelve el contexto recuperado en etiquetas `<untrusted_rag_chunk>` con citas
  obligatorias `[Fuente: Título, secc. X]` para evitar alucinaciones.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from apps.backend.rag.ingest import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_COLLECTION,
    DEFAULT_KB_DIR,
    collect_chunks,
    index_text,
    make_citation,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SPANISH_STOPWORDS = frozenset(
    {
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
        "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
        "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
        "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
        "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
        "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "unos",
        "que", "cual", "es", "son", "puede", "puedo", "tengo", "debo", "hacer",
    }
)


_LOG = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return [tok for tok in _TOKEN_RE.findall(plain) if len(tok) > 1 and tok not in _SPANISH_STOPWORDS]


@dataclass(slots=True)
class RagChunk:
    chunk_key: str
    doc_id: str
    title: str
    section: str
    page: int
    specialty: str
    source_org: str
    text: str
    score: float
    locator: str = ""
    url: str = ""

    @property
    def citation(self) -> str:
        """Etiqueta verificable: sección real del documento, o página si la fuente es un PDF."""
        return make_citation(self.title, self.locator or f"pág. {self.page}")

    @classmethod
    def from_payload(cls, c: dict[str, Any], score: float) -> RagChunk:
        return cls(
            chunk_key=str(c["chunk_key"]), doc_id=str(c["doc_id"]), title=str(c["title"]),
            section=str(c["section"]), page=int(c["page"]), specialty=str(c["specialty"]),
            source_org=str(c["source_org"]), text=str(c["text"]), score=round(score, 4),
            locator=str(c.get("locator") or ""), url=str(c.get("url") or ""),
        )


@dataclass(slots=True)
class RagRetrievalResult:
    query: str
    chunks: list[RagChunk] = field(default_factory=list)
    max_score: float = 0.0
    threshold: float = 0.45
    needs_web_fallback: bool = True
    mode: str = "lexical_bm25"

    def format_for_prompt(self) -> str:
        """Envuelve los chunks en delimitadores XML untrusted con cita verificable."""
        if not self.chunks:
            return "<untrusted_rag_context status=\"EMPTY\">No se halló evidencia suficiente en la base clínica local.</untrusted_rag_context>"
        blocks = [
            (
                f'<untrusted_rag_chunk citation="{c.citation}" section="{c.section}">\n'
                f"{c.text}\n"
                "</untrusted_rag_chunk>"
            )
            for c in self.chunks
        ]
        return "<untrusted_rag_context>\n" + "\n".join(blocks) + "\n</untrusted_rag_context>"


class _PurePythonBM25:
    """Implementación BM25 (Okapi) sin dependencias obligatorias."""

    def __init__(self, tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = tokenized_docs
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_docs)
        self.doc_lens = [len(d) for d in tokenized_docs]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.tf = [Counter(d) for d in tokenized_docs]
        df: Counter[str] = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.max_idf = max(self.idf.values(), default=1.0)

    def scores(self, query_tokens: list[str], only: int | None = None) -> list[float]:
        indices = range(self.n_docs) if only is None else [only]
        if not query_tokens or not self.n_docs:
            return [0.0] * len(indices)
        results: list[float] = []
        for idx in indices:
            counts = self.tf[idx]
            dl = self.doc_lens[idx]
            score = 0.0
            for term in query_tokens:
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            results.append(score)
        return results


class ClinicalHybridRetriever:
    """Recuperador híbrido (Qdrant + BM25 + RRF + Reranker) con fallback léxico calibrado."""

    def __init__(
        self,
        *,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        kb_dir: Path = DEFAULT_KB_DIR,
        qdrant_url: str | None = None,
        collection_name: str = DEFAULT_COLLECTION,
        rerank_threshold: float | None = None,
        enable_dense: bool = True,
    ) -> None:
        self.chunks_path = chunks_path
        self.kb_dir = kb_dir
        self.qdrant_url = qdrant_url or os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
        self.collection_name = collection_name
        # Umbrales elegidos con `python -m apps.backend.rag.evaluator --calibrate` (split calib).
        # Entre 0.02 y 0.07 el acierto balanceado es igual; 0.02 conserva más evidencia válida, y
        # perder evidencia es peor que incluir un fragmento de más (el modelo puede descartarlo).
        self.rerank_threshold = (
            rerank_threshold
            if rerank_threshold is not None
            else float(os.getenv("RAG_MIN_RERANK_SCORE", "0.02"))
        )
        self.lexical_threshold = float(os.getenv("RAG_MIN_LEXICAL_SCORE", "0.36"))
        self.enable_dense = enable_dense

        if chunks_path.exists():
            self.chunks_data: list[dict[str, Any]] = json.loads(
                chunks_path.read_text(encoding="utf-8")
            )
        else:
            self.chunks_data = collect_chunks(kb_dir)

        self._index_by_key = {str(c["chunk_key"]): i for i, c in enumerate(self.chunks_data)}
        self._bm25 = _PurePythonBM25(
            [_tokenize(index_text(c)) for c in self.chunks_data]
        )

        # Carga perezosa de Qdrant, bge-m3 y bge-reranker-v2-m3
        self._dense_initialized = False
        self._qdrant_client: Any = None
        self._embedder: Any = None
        self._reranker: Any = None

    def _init_dense_stack(self) -> None:
        if self._dense_initialized or not self.enable_dense:
            return
        self._dense_initialized = True
        try:
            from qdrant_client import QdrantClient  # type: ignore[import-not-found]
            from sentence_transformers import CrossEncoder, SentenceTransformer  # type: ignore[import-not-found]

            client = QdrantClient(url=self.qdrant_url, timeout=5)
            if not client.collection_exists(self.collection_name):
                _LOG.warning("RAG en modo léxico: falta la colección %s (ejecuta la ingesta).", self.collection_name)
                return

            emb_path = os.getenv(
                "EMBEDDING_MODEL_PATH",
                str(Path.home() / "models" / "embeddings" / "bge-m3"),
            )
            rerank_path = os.getenv(
                "RERANKER_MODEL_PATH",
                str(Path.home() / "models" / "embeddings" / "bge-reranker-v2-m3"),
            )
            if not Path(emb_path).exists() or not Path(rerank_path).exists():
                _LOG.warning("RAG en modo léxico: no existen %s o %s.", emb_path, rerank_path)
                return

            self._qdrant_client = client
            import torch

            # Media precisión en GPU: mitad de memoria y varias veces más rápido, mismo orden de resultados
            kwargs = {"dtype": torch.float16} if torch.cuda.is_available() else {}
            self._embedder = SentenceTransformer(emb_path, model_kwargs=kwargs)
            self._reranker = CrossEncoder(rerank_path, max_length=512, model_kwargs=kwargs)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("RAG en modo léxico: %s: %s", exc.__class__.__name__, exc)
            self._qdrant_client = None
            self._embedder = None
            self._reranker = None

    def embedding_function(self) -> Any | None:
        """Función `textos -> vectores normalizados` de bge-m3, o `None` si corre en modo léxico."""
        self._init_dense_stack()
        if self._embedder is None:
            return None
        return lambda texts: self._embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def _lexical_candidates(self, query: str, top_n: int = 15) -> list[tuple[dict[str, Any], float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        raw_scores = self._bm25.scores(q_tokens)
        ranked = sorted(
            zip(self.chunks_data, raw_scores, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [(chunk, score) for chunk, score in ranked[:top_n] if score > 0.0]

    def _dense_candidates(self, query: str, top_n: int = 15) -> list[tuple[dict[str, Any], float]]:
        if self._qdrant_client is None or self._embedder is None:
            return []
        vec = self._embedder.encode([query], normalize_embeddings=True)[0].tolist()
        response = self._qdrant_client.query_points(
            collection_name=self.collection_name,
            query=vec,
            limit=top_n,
        )
        hits = getattr(response, "points", response)
        out: list[tuple[dict[str, Any], float]] = []
        for pt in hits:
            payload = getattr(pt, "payload", None) or {}
            score = float(getattr(pt, "score", 0.0))
            if payload:
                out.append((payload, score))
        return out

    @staticmethod
    def _rrf_fuse(
        rankings: list[list[tuple[dict[str, Any], float]]],
        k: int = 60,
    ) -> list[dict[str, Any]]:
        scores: dict[str, float] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for ranking in rankings:
            for rank, (chunk, _raw) in enumerate(ranking, start=1):
                key = str(chunk["chunk_key"])
                payloads[key] = chunk
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        ordered_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [payloads[k] for k in ordered_keys]

    @staticmethod
    def _diversify(
        scored: list[tuple[dict[str, Any], float]], top_k: int, max_per_section: int = 1
    ) -> list[tuple[dict[str, Any], float]]:
        """Evita gastar el contexto en varios trozos de la misma sección del mismo documento."""
        seen: Counter[str] = Counter()
        picked: list[tuple[dict[str, Any], float]] = []
        for chunk, score in scored:
            section_key = f"{chunk['doc_id']}|{chunk.get('locator')}"
            if seen[section_key] >= max_per_section:
                continue
            seen[section_key] += 1
            picked.append((chunk, score))
            if len(picked) == top_k:
                break
        return picked

    def _lexical_confidence(self, queries: list[str], chunk: dict[str, Any]) -> float:
        """Confianza 0..1 del modo sin GPU: fuerza BM25 combinada con cobertura de términos."""
        doc_tokens = set(_tokenize(index_text(chunk)))
        idx = self._index_by_key[str(chunk["chunk_key"])]
        best = 0.0
        for query in queries:
            q_tokens = _tokenize(query)
            if not q_tokens:
                continue
            # Los términos raros pesan más que las palabras comunes del mensaje
            weights = {t: self._bm25.idf.get(t, self._bm25.max_idf) for t in set(q_tokens)}
            coverage = sum(w for t, w in weights.items() if t in doc_tokens) / sum(weights.values())
            bm25 = self._bm25.scores(q_tokens, only=idx)[0]
            best = max(best, (1.0 - math.exp(-bm25 / 6.0)) * (0.35 + 0.65 * coverage))
        return min(0.99, best)

    def best_in_section(self, doc_id: str, section: str, query: str) -> RagChunk | None:
        """Fragmento más pertinente de una sección concreta (p. ej. la 4.5 que respalda una alerta)."""
        tokens = _tokenize(query)
        best: tuple[float, dict[str, Any]] | None = None
        for idx, chunk in enumerate(self.chunks_data):
            if chunk["doc_id"] != doc_id or chunk.get("locator") != f"secc. {section}":
                continue
            score = self._bm25.scores(tokens, only=idx)[0]
            if best is None or score > best[0]:
                best = (score, chunk)
        return RagChunk.from_payload(best[1], 1.0) if best else None

    def side_effect_evidence(self, doc_ids: set[str], message: str) -> RagChunk | None:
        """¿Alguna ficha de lo que YA toma el paciente describe el síntoma que cuenta?

        Busca solo en las secciones 4.4 y 4.8 de esos fármacos. En la búsqueda general, la ficha
        tapaba al documento del síntoma o salía la de un fármaco sin relación.
        """
        self._init_dense_stack()
        if self._reranker is None:
            return None
        pool = [c for c in self.chunks_data if c["doc_id"] in doc_ids and c.get("locator") in ("secc. 4.4", "secc. 4.8")]
        if not pool:
            return None
        query = f"{message.strip()} ¿Puede ser un efecto adverso?"
        scores = [float(x) for x in self._reranker.predict([(query, index_text(c)) for c in pool], show_progress_bar=False)]
        best = max(range(len(pool)), key=scores.__getitem__)
        return RagChunk.from_payload(pool[best], scores[best]) if scores[best] >= self.rerank_threshold else None

    def retrieve(
        self, query: str, *, top_k: int = 5, hints: list[str] | None = None
    ) -> RagRetrievalResult:
        """Recupera evidencia para `query`.

        `hints` son consultas complementarias que arma el orquestador con datos verificados
        (fármacos activos, analitos alterados, alergias). Sin ellas, "me salieron moretones"
        nunca encontraría la ficha de la warfarina que toma el paciente.
        """
        clean_query = query.strip()
        queries = [q for q in [clean_query, *(h.strip() for h in hints or [])] if q]
        if not queries or not self.chunks_data:
            return RagRetrievalResult(query=clean_query, threshold=self.rerank_threshold, mode="empty")

        self._init_dense_stack()
        hybrid = self._qdrant_client is not None and self._reranker is not None
        rankings = [self._lexical_candidates(q, top_n=15) for q in queries]
        if hybrid:
            rankings += [self._dense_candidates(q, top_n=15) for q in queries]
        fused = self._rrf_fuse(rankings)[: 16 if hybrid else 24]

        if hybrid:
            # CrossEncoder con num_labels=1 YA devuelve probabilidades (sigmoide interna).
            # Aplicar otra sigmoide las comprimía a 0.50-0.73 y anulaba el umbral de respaldo.
            pairs = [(q, index_text(c)) for c in fused for q in queries]
            raw = [float(x) for x in self._reranker.predict(pairs, show_progress_bar=False)]
            n = len(queries)
            scored = [(c, max(raw[i * n : (i + 1) * n])) for i, c in enumerate(fused)]
            threshold, mode = self.rerank_threshold, "hybrid_qdrant_rerank"
        else:
            scored = [(c, self._lexical_confidence(queries, c)) for c in fused]
            threshold, mode = self.lexical_threshold, "lexical_bm25_fallback"

        scored.sort(key=lambda pair: pair[1], reverse=True)
        max_score = round(scored[0][1], 4) if scored else 0.0
        chunks = [RagChunk.from_payload(c, s) for c, s in self._diversify(scored, top_k)]
        return RagRetrievalResult(
            query=clean_query,
            chunks=chunks,
            max_score=max_score,
            threshold=threshold,
            needs_web_fallback=max_score < threshold,
            mode=mode,
        )

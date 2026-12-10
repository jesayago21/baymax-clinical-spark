"""Recuperador clínico híbrido (Qdrant denso + BM25 léxico + RRF + bge-reranker-v2-m3).

Características clave:
- En el DGX Spark utiliza recuperación híbrida completa (Qdrant `bge-m3` + BM25 +
  Reciprocal Rank Fusion + `bge-reranker-v2-m3`).
- Si Qdrant o los modelos densos aún no están levantados (por ejemplo en pruebas
  locales sin GPU), degrada limpiamente a un motor BM25 puro calibrado.
- Calcula `needs_web_fallback` automáticamente cuando la confianza de recuperación
  es inferior al umbral mínimo, habilitando el respaldo de `medical-websearch` MCP.
- Envuelve el contexto recuperado en etiquetas `<untrusted_rag_chunk>` con citas
  obligatorias `[Fuente: Título, pág. X]` para evitar alucinaciones.
"""

from __future__ import annotations

import json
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

    @property
    def citation(self) -> str:
        return f"[Fuente: {self.title}, pág. {self.page}]"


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
                f'<untrusted_rag_chunk citation="{c.citation}" '
                f'section="{c.section}" score="{c.score:.3f}">\n'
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

    def scores(self, query_tokens: list[str]) -> list[float]:
        if not query_tokens or not self.n_docs:
            return [0.0] * self.n_docs
        results: list[float] = []
        for idx, counts in enumerate(self.tf):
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
        self.rerank_threshold = (
            rerank_threshold
            if rerank_threshold is not None
            else float(os.getenv("RAG_MIN_RERANK_SCORE", "0.45"))
        )
        self.enable_dense = enable_dense

        if chunks_path.exists():
            self.chunks_data: list[dict[str, Any]] = json.loads(
                chunks_path.read_text(encoding="utf-8")
            )
        else:
            self.chunks_data = collect_chunks(kb_dir)

        self._chunk_by_key = {str(c["chunk_key"]): c for c in self.chunks_data}
        self._bm25 = _PurePythonBM25(
            [_tokenize(f"{c['title']} {c['section']} {c['text']}") for c in self.chunks_data]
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
                return

            self._qdrant_client = client
            self._embedder = SentenceTransformer(emb_path)
            self._reranker = CrossEncoder(rerank_path)
        except Exception:  # noqa: BLE001
            self._qdrant_client = None
            self._embedder = None
            self._reranker = None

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
        dense: list[tuple[dict[str, Any], float]],
        lexical: list[tuple[dict[str, Any], float]],
        k: int = 60,
    ) -> list[dict[str, Any]]:
        scores: dict[str, float] = {}
        payloads: dict[str, dict[str, Any]] = {}
        for ranking in (dense, lexical):
            for rank, (chunk, _raw) in enumerate(ranking, start=1):
                key = str(chunk["chunk_key"])
                payloads[key] = chunk
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        ordered_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
        return [payloads[k] for k in ordered_keys]

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1.0 / (1.0 + z)
        z = math.exp(x)
        return z / (1.0 + z)

    def retrieve(self, query: str, *, top_k: int = 5) -> RagRetrievalResult:
        """Ejecuta recuperación híbrida y determina si se requiere respaldo web."""
        clean_query = query.strip()
        if not clean_query or not self.chunks_data:
            return RagRetrievalResult(
                query=clean_query,
                chunks=[],
                max_score=0.0,
                threshold=self.rerank_threshold,
                needs_web_fallback=True,
                mode="empty",
            )

        self._init_dense_stack()
        lexical = self._lexical_candidates(clean_query, top_n=15)

        if self._qdrant_client is not None and self._reranker is not None:
            dense = self._dense_candidates(clean_query, top_n=15)
            fused = self._rrf_fuse(dense, lexical)[:12]
            if not fused:
                return RagRetrievalResult(
                    query=clean_query,
                    chunks=[],
                    max_score=0.0,
                    threshold=self.rerank_threshold,
                    needs_web_fallback=True,
                    mode="hybrid_qdrant_rerank",
                )
            pairs = [(clean_query, c["text"]) for c in fused]
            raw_logits = self._reranker.predict(pairs)
            scored = [
                (chunk, self._sigmoid(float(logit)))
                for chunk, logit in zip(fused, raw_logits, strict=True)
            ]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            top_items = scored[:top_k]
            chunks = [
                RagChunk(
                    chunk_key=str(c["chunk_key"]),
                    doc_id=str(c["doc_id"]),
                    title=str(c["title"]),
                    section=str(c["section"]),
                    page=int(c["page"]),
                    specialty=str(c["specialty"]),
                    source_org=str(c["source_org"]),
                    text=str(c["text"]),
                    score=round(score, 4),
                )
                for c, score in top_items
            ]
            max_score = chunks[0].score if chunks else 0.0
            return RagRetrievalResult(
                query=clean_query,
                chunks=chunks,
                max_score=max_score,
                threshold=self.rerank_threshold,
                needs_web_fallback=max_score < self.rerank_threshold,
                mode="hybrid_qdrant_rerank",
            )

        # Fallback léxico BM25 calibrado (0.0 .. 1.0) para pruebas sin Qdrant/GPU
        q_tokens = set(_tokenize(clean_query))
        scored_lexical: list[tuple[dict[str, Any], float]] = []
        for chunk, bm25_score in lexical[: max(top_k, 10)]:
            doc_tokens = set(_tokenize(f"{chunk['title']} {chunk['section']} {chunk['text']}"))
            coverage = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            # Combinación estable de fuerza BM25 y cobertura léxica de términos clínicos
            calibrated = round(min(0.99, (1.0 - math.exp(-bm25_score / 4.5)) * (0.45 + 0.55 * coverage)), 4)
            scored_lexical.append((chunk, calibrated))

        scored_lexical.sort(key=lambda pair: pair[1], reverse=True)
        top_items = scored_lexical[:top_k]
        chunks = [
            RagChunk(
                chunk_key=str(c["chunk_key"]),
                doc_id=str(c["doc_id"]),
                title=str(c["title"]),
                section=str(c["section"]),
                page=int(c["page"]),
                specialty=str(c["specialty"]),
                source_org=str(c["source_org"]),
                text=str(c["text"]),
                score=score,
            )
            for c, score in top_items
        ]
        max_score = chunks[0].score if chunks else 0.0
        return RagRetrievalResult(
            query=clean_query,
            chunks=chunks,
            max_score=max_score,
            threshold=self.rerank_threshold,
            needs_web_fallback=max_score < self.rerank_threshold,
            mode="lexical_bm25_fallback",
        )

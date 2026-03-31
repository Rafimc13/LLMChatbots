from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import RAG_DOCS_DIR, RAG_INDEX_PATH, get_settings
from src.openai_wrapper import OpenAIWrapper
from src.schemas import RetrievalHit


TOKEN_PATTERN = re.compile(r"\b[a-z0-9_-]{2,}\b", re.IGNORECASE)


@dataclass(slots=True)
class RAGDocument:
    title: str
    source: str
    text: str


class SimpleRAG:
    def __init__(
        self,
        docs_dir: Path | None = None,
        index_path: Path | None = None,
        wrapper: OpenAIWrapper | None = None,
    ) -> None:
        self.docs_dir = docs_dir or RAG_DOCS_DIR
        self.index_path = index_path or RAG_INDEX_PATH
        self.wrapper = wrapper or OpenAIWrapper(get_settings())
        self.documents = self._load_documents()
        self._index_cache: dict[str, list[dict[str, object]]] | None = None

    def _document_sources(self) -> list[str]:
        return [document.source for document in self.documents]

    def _load_documents(self) -> list[RAGDocument]:
        documents: list[RAGDocument] = []
        for path in sorted(self.docs_dir.rglob("README.md")):
            relative_parent = path.parent.relative_to(self.docs_dir)
            source = relative_parent.as_posix() + "/README.md"
            documents.append(
                RAGDocument(
                    title=path.parent.name.replace("_", " "),
                    source=source,
                    text=path.read_text(encoding="utf-8"),
                )
            )
        return documents

    def _tokenize(self, text: str) -> set[str]:
        return set(TOKEN_PATTERN.findall(text.lower()))

    def _load_cached_index(self) -> list[dict[str, object]] | None:
        if not self.index_path.exists():
            return None
        with self.index_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("document_count") != len(self.documents):
            return None
        if payload.get("document_sources") != self._document_sources():
            return None
        return payload.get("records")

    def build_index(self, force_rebuild: bool = False) -> list[dict[str, object]]:
        if self._index_cache is not None and not force_rebuild:
            return self._index_cache

        if not force_rebuild:
            cached = self._load_cached_index()
            if cached is not None:
                self._index_cache = cached
                return cached

        records: list[dict[str, object]] = []
        if self.wrapper.is_configured:
            embeddings = self.wrapper.get_embeddings([doc.text for doc in self.documents])
            for document, embedding in zip(self.documents, embeddings, strict=True):
                records.append(
                    {
                        "title": document.title,
                        "source": document.source,
                        "text": document.text,
                        "embedding": embedding.tolist(),
                    }
                )
        else:
            for document in self.documents:
                records.append(
                    {
                        "title": document.title,
                        "source": document.source,
                        "text": document.text,
                        "tokens": sorted(self._tokenize(document.text)),
                    }
                )

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "document_count": len(self.documents),
                    "document_sources": self._document_sources(),
                    "records": records,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )

        self._index_cache = records
        return records

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if math.isclose(float(denominator), 0.0):
            return 0.0
        return float(np.dot(left, right) / denominator)

    def search(self, query: str, top_k: int = 3) -> list[RetrievalHit]:
        records = self.build_index()

        if self.wrapper.is_configured:
            query_vector = self.wrapper.get_embeddings([query])[0]
            scored = []
            for record in records:
                score = self._cosine_similarity(query_vector, np.array(record["embedding"], dtype=float))
                scored.append((score, record))
        else:
            query_tokens = self._tokenize(query)
            scored = []
            for record in records:
                tokens = set(record["tokens"])
                overlap = len(query_tokens & tokens)
                score = overlap / max(1, len(query_tokens))
                scored.append((float(score), record))

        top_hits = sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]
        hits: list[RetrievalHit] = []
        for score, record in top_hits:
            excerpt = str(record["text"]).strip().replace("\n", " ")[:220]
            hits.append(
                RetrievalHit(
                    title=str(record["title"]),
                    source=str(record["source"]),
                    score=round(score, 4),
                    excerpt=excerpt,
                )
            )
        return hits

    def search_as_text(self, query: str, top_k: int = 3) -> str:
        hits = self.search(query=query, top_k=top_k)
        lines = []
        for hit in hits:
            lines.append(f"- {hit.source} | score={hit.score}: {hit.excerpt}")
        return "\n".join(lines)

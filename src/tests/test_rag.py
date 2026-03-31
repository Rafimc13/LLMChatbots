from __future__ import annotations

from pathlib import Path

from src.rag.simple_rag import SimpleRAG


class FakeEmbeddingWrapper:
    is_configured = False


def _write_doc(root: Path, folder_name: str, content: str) -> None:
    doc_dir = root / folder_name
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "README.md").write_text(content, encoding="utf-8")


def test_rag_loads_recursive_readme_documents(tmp_path: Path) -> None:
    _write_doc(tmp_path, "01_vectors", "Vector databases store embeddings for similarity search.")
    _write_doc(tmp_path, "02_tools", "Tool calling helps models use structured actions.")

    rag = SimpleRAG(docs_dir=tmp_path, index_path=tmp_path / "index.json", wrapper=FakeEmbeddingWrapper())

    assert [document.source for document in rag.documents] == [
        "01_vectors/README.md",
        "02_tools/README.md",
    ]


def test_rag_search_returns_relevant_hits_with_lexical_fallback(tmp_path: Path) -> None:
    _write_doc(tmp_path, "01_vectors", "Vector databases store embeddings for similarity search.")
    _write_doc(tmp_path, "02_memory", "Session memory preserves previous turns in a conversation.")

    rag = SimpleRAG(docs_dir=tmp_path, index_path=tmp_path / "index.json", wrapper=FakeEmbeddingWrapper())

    hits = rag.search("How do vector databases help similarity search?", top_k=1)

    assert len(hits) == 1
    assert hits[0].source == "01_vectors/README.md"
    assert "similarity search" in hits[0].excerpt.lower()


def test_rag_cache_invalidates_when_document_sources_change(tmp_path: Path) -> None:
    _write_doc(tmp_path, "01_vectors", "Vector databases store embeddings for similarity search.")
    index_path = tmp_path / "index.json"
    rag = SimpleRAG(docs_dir=tmp_path, index_path=index_path, wrapper=FakeEmbeddingWrapper())
    rag.build_index()

    _write_doc(tmp_path, "02_agents", "Agent orchestration coordinates specialist components.")
    rag_after_change = SimpleRAG(docs_dir=tmp_path, index_path=index_path, wrapper=FakeEmbeddingWrapper())

    assert rag_after_change._load_cached_index() is None
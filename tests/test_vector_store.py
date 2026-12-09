from unittest.mock import MagicMock

import numpy as np
import pytest

from config.constants import RetrievalStrategy
from core.vector_store import VectorStore
from models.database import DocumentChunk, get_db_session


@pytest.fixture
def store():
    """A VectorStore with no vector backend, for testing sparse and hybrid logic."""
    s = VectorStore.__new__(VectorStore)
    s.vector_store_type = "chroma"
    s._keyword_index = None
    return s


@pytest.fixture
def stored_chunks():
    rows = [
        ("k1", "Contracts must be retained for seven years under the statute."),
        ("k2", "Patient records are stored in an encrypted medical database."),
        ("k3", "Quarterly financial reports include revenue and operating margin."),
    ]
    session = get_db_session()
    session.query(DocumentChunk).delete()
    for chunk_id, text in rows:
        session.add(DocumentChunk(
            chunk_id=chunk_id, text=text, source=f"{chunk_id}.txt", file_type="text",
            file_hash="h", chunk_hash=chunk_id, chunk_length=len(text),
        ))
    session.commit()
    session.close()
    yield
    session = get_db_session()
    session.query(DocumentChunk).delete()
    session.commit()
    session.close()


def test_sparse_search_uses_bm25_over_stored_chunks(store, stored_chunks):
    results = store.search(np.zeros(3), top_k=3, strategy=RetrievalStrategy.SPARSE,
                           query_text="revenue margin")
    assert [m["chunk_id"] for _, m in results] == ["k3"]
    assert results[0][1]["text"].startswith("Quarterly financial reports")


def test_keyword_index_is_rebuilt_after_new_vectors(store, stored_chunks):
    store.search(np.zeros(3), 3, RetrievalStrategy.SPARSE, query_text="statute")
    assert store._keyword_index is not None

    store._add_to_chroma = MagicMock()
    store._store_in_database = MagicMock()
    store.add_vectors(np.zeros((1, 3)), [{"chunk_id": "k4", "text": "new"}])
    assert store._keyword_index is None


def test_hybrid_search_fuses_dense_and_sparse_with_rrf(store, stored_chunks):
    store._dense_search = MagicMock(return_value=[
        (0.9, {"chunk_id": "k2", "text": "patient"}),
        (0.8, {"chunk_id": "k1", "text": "contracts"}),
    ])
    results = store.search(np.zeros(3), top_k=3, strategy=RetrievalStrategy.HYBRID,
                           query_text="contracts statute")
    # k1 is found by both retrievers, so RRF puts it ahead of k2.
    assert [m["chunk_id"] for _, m in results] == ["k1", "k2"]


def test_sparse_without_query_text_falls_back_to_dense(store):
    store._dense_search = MagicMock(return_value=[(0.5, {"chunk_id": "d"})])
    results = store.search(np.zeros(3), top_k=1, strategy=RetrievalStrategy.SPARSE)
    store._dense_search.assert_called_once()
    assert results == [(0.5, {"chunk_id": "d"})]


def test_dense_search_returns_chunk_text_from_chroma_documents(store):
    store.collection = MagicMock()
    store.collection.query.return_value = {
        "distances": [[0.25]],
        "metadatas": [[{"chunk_id": "c", "source": "a.txt"}]],
        "documents": [["chunk body"]],
    }
    (score, meta), = store._dense_search(np.zeros(3), top_k=1)
    assert score == pytest.approx(0.75)
    assert meta == {"chunk_id": "c", "source": "a.txt", "text": "chunk body"}

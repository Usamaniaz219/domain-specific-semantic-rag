from core.keyword_index import BM25Index, tokenize

CHUNKS = [
    {"chunk_id": "c1", "text": "Contracts must be retained for seven years under the statute."},
    {"chunk_id": "c2", "text": "Patient records are stored in an encrypted medical database."},
    {"chunk_id": "c3", "text": "Quarterly financial reports include revenue and operating margin."},
    {"chunk_id": "c4", "text": "The retention statute applies to all signed contracts and amendments."},
]


def ids(results):
    return [meta["chunk_id"] for _, meta in results]


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the Retention STATUTE?") == ["retention", "statute"]


def test_search_ranks_chunks_with_more_query_terms_first():
    index = BM25Index(CHUNKS)
    results = index.search("contracts retention statute", top_k=4)
    assert ids(results)[:2] == ["c4", "c1"]


def test_search_leaves_out_chunks_without_query_terms():
    index = BM25Index(CHUNKS)
    results = index.search("encrypted patient records", top_k=4)
    assert ids(results) == ["c2"]


def test_search_respects_top_k():
    index = BM25Index(CHUNKS)
    assert len(index.search("contracts statute revenue records", top_k=2)) == 2


def test_search_is_deterministic():
    index = BM25Index(CHUNKS)
    first = index.search("statute contracts", top_k=4)
    assert all(index.search("statute contracts", top_k=4) == first for _ in range(5))


def test_search_returns_full_chunk_metadata():
    index = BM25Index([{"chunk_id": "x", "text": "revenue growth", "source": "q3.pdf"}])
    (score, meta), = index.search("revenue", top_k=1)
    assert meta == {"chunk_id": "x", "text": "revenue growth", "source": "q3.pdf"}
    assert isinstance(score, float)


def test_empty_index_and_stopword_only_query_return_nothing():
    assert BM25Index([]).search("anything") == []
    assert BM25Index(CHUNKS).search("what is the") == []

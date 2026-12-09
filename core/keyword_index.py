"""BM25 keyword index used for sparse and hybrid retrieval."""
import re
from typing import Any, Dict, List, Tuple

from rank_bm25 import BM25Okapi

# Small English stopword list: enough to stop BM25 rewarding "the" and "of"
# without pulling in NLTK data downloads.
STOPWORDS = frozenset("""
a an and are as at be but by for from has have how i in is it its of on or
that the this to was were what when where which who why will with you your
""".split())

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Lowercase, split on non-word characters and drop stopwords."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """In-memory BM25 (Okapi) index over document chunks.

    Each chunk is a metadata dict that must contain a ``text`` key; the
    whole dict is returned with each search hit.
    """

    def __init__(self, chunks: List[Dict[str, Any]]):
        tokenized = [(c, tokenize(c.get("text", ""))) for c in chunks]
        tokenized = [(c, toks) for c, toks in tokenized if toks]
        self.chunks = [c for c, _ in tokenized]
        self._token_sets = [set(toks) for _, toks in tokenized]
        self._bm25 = BM25Okapi([toks for _, toks in tokenized]) if tokenized else None

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Dict[str, Any]]]:
        """Return up to ``top_k`` (score, chunk) pairs, best first.

        Chunks that share no terms with the query are left out.
        """
        query_tokens = tokenize(query)
        if self._bm25 is None or not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        query_terms = set(query_tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for i in ranked:
            # BM25Okapi can give matching terms a zero or negative IDF in tiny
            # corpora, so decide relevance by term overlap, not score sign.
            if query_terms.isdisjoint(self._token_sets[i]):
                continue
            results.append((float(scores[i]), self.chunks[i]))
            if len(results) == top_k:
                break
        return results

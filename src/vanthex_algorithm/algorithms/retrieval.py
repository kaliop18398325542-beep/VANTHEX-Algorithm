import math
import re
from collections import Counter
from collections.abc import Iterable

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)

def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]

class BM25Index:
    """Small in-memory BM25 index; intended as a baseline, not a vector DB."""
    def __init__(self, documents: Iterable[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self.tokens = [tokenize(text) for _, text in self.documents]
        self.lengths = [len(x) for x in self.tokens]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.term_freq = [Counter(x) for x in self.tokens]
        self.doc_freq = Counter()
        for terms in self.term_freq:
            self.doc_freq.update(terms.keys())

    def search(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        qterms = set(tokenize(query))
        n = len(self.documents)
        scored = []
        for i, (doc_id, _) in enumerate(self.documents):
            score = 0.0
            dl = self.lengths[i]
            for term in qterms:
                tf = self.term_freq[i].get(term, 0)
                if not tf:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * dl / max(1e-9, self.avgdl))
                score += idf * tf * (self.k1 + 1) / denom
            scored.append((doc_id, score))
        return sorted(scored, key=lambda x: (-x[1], x[0]))[:limit]

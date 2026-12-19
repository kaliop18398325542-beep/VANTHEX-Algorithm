import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable

_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Basic Unicode tokenization; contiguous Chinese text is not segmented."""
    if not isinstance(text, str):
        raise TypeError("text 必须是字符串")
    return [token.lower() for token in _TOKEN_RE.findall(text)]


class BM25Index:
    """In-memory BM25 baseline with an inverted index.

    The default tokenizer is intentionally dependency-free and is not a
    Chinese word segmenter. Supply a tokenizer for language-specific analysis.
    """

    def __init__(
        self,
        documents: Iterable[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
        *,
        tokenizer: Callable[[str], list[str]] | None = None,
    ):
        try:
            k1, b = float(k1), float(b)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("k1 和 b 必须为数值") from exc
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 必须为有限正数")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b 必须位于 [0, 1]")
        self.k1, self.b = k1, b
        self.tokenizer = tokenize if tokenizer is None else tokenizer
        self.documents = list(documents)
        ids = [doc_id for doc_id, _ in self.documents]
        if any(not isinstance(doc_id, str) for doc_id in ids):
            raise ValueError("文档 ID 必须为字符串")
        if len(set(ids)) != len(ids):
            raise ValueError("文档 ID 必须唯一")
        if any(not isinstance(text, str) for _, text in self.documents):
            raise ValueError("文档内容必须为字符串")

        self.tokens = [self._tokens(text) for _, text in self.documents]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.term_freq = [Counter(tokens) for tokens in self.tokens]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_freq: Counter[str] = Counter()
        for index, frequencies in enumerate(self.term_freq):
            for term, frequency in frequencies.items():
                self.postings[term].append((index, frequency))
                self.doc_freq[term] += 1

    def _tokens(self, text: str) -> list[str]:
        tokens = self.tokenizer(text)
        if not isinstance(tokens, list) or any(not isinstance(t, str) for t in tokens):
            raise ValueError("tokenizer 必须返回字符串列表")
        return [token.lower() for token in tokens if token]

    def search(self, query: str, limit: int = 5) -> list[tuple[str, float]]:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("limit 必须为非负整数")
        if limit == 0:
            return []
        query_terms = sorted(set(self._tokens(query)))
        if not query_terms or not self.documents:
            return []

        n = len(self.documents)
        scores: dict[int, float] = defaultdict(float)
        for term in query_terms:
            for index, tf in self.postings.get(term, ()):
                df = self.doc_freq[term]
                idf = math.log1p((n - df + 0.5) / (df + 0.5))
                dl = self.lengths[index]
                length_norm = 1.0 - self.b + self.b * dl / self.avgdl
                denominator = tf + self.k1 * length_norm
                scores[index] += idf * tf * (self.k1 + 1.0) / denominator

        ranked = [
            (self.documents[index][0], score)
            for index, score in scores.items()
        ]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))[:limit]

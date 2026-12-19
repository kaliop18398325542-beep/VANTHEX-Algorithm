from vanthex_algorithm.runtime.memory import MemoryStore
from vanthex_algorithm.runtime.semantic_retrieval import SemanticMemoryRetriever


class FakeEmbedder:
    def embed(self, texts):
        values = [texts] if isinstance(texts, str) else list(texts)
        vectors = []
        for text in values:
            lower = text.lower()
            if "猫" in lower or "cat" in lower:
                vectors.append([1.0, 0.0])
            elif "天气" in lower or "weather" in lower:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.7, 0.7])
        return vectors


def test_semantic_retriever_ranks_by_cosine(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.put("猫喜欢晒太阳", namespace="test")
    store.put("今天天气晴朗", namespace="test")
    retriever = SemanticMemoryRetriever(store, FakeEmbedder(), namespace="test")

    hits = retriever.search("cat", limit=2)

    assert hits[0].record.content == "猫喜欢晒太阳"
    assert hits[0].score > hits[1].score


def test_semantic_retriever_refreshes_updated_records(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    record = store.put("猫喜欢晒太阳", namespace="test")
    retriever = SemanticMemoryRetriever(store, FakeEmbedder(), namespace="test")
    assert retriever.search("cat")[0].record.memory_id == record.memory_id

    store.put("今天天气晴朗", namespace="test", memory_id=record.memory_id)
    hits = retriever.search("weather")
    assert hits[0].record.content == "今天天气晴朗"

def test_semantic_retriever_handles_empty_query_and_deleted_records(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    record = store.put("猫喜欢晒太阳", namespace="test")
    retriever = SemanticMemoryRetriever(store, FakeEmbedder(), namespace="test")

    assert retriever.search("   ") == []
    assert retriever.search("cat")
    assert store.delete(record.memory_id, namespace="test")
    assert retriever.search("cat") == []

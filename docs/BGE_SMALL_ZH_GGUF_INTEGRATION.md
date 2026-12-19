# BGE Small Chinese GGUF Integration

## Audited artifact

The uploaded artifact is `bge-small-zh-v1.5-q8_0.gguf` (26,472,640 bytes) plus its tensor index. The index contains 69 tensors: 4 BERT encoder blocks, hidden width 512, intermediate width 2048, 8 attention heads and vocabulary size 21,128. Tensor-shape multiplication gives 23,691,264 parameters. The payload listed by the index totals 26,026,240 bytes; the remaining file bytes are GGUF metadata/alignment overhead.

The per-tensor inventory is recorded in `configs/models/bge-small-zh-v1.5-q8_0.tensor-manifest.json`.

## What the weights are for

BGE is a bidirectional BERT text-embedding encoder. It maps Chinese text to 512-dimensional vectors for semantic similarity and retrieval. It is not an autoregressive language model and cannot generate assistant responses by itself.

Do not copy these tensors into VANTHEX-Base decoder layers. The current VANTHEX base profile uses a 768-wide causal decoder, while this BGE checkpoint uses a 512-wide bidirectional encoder with different tokenizer, attention semantics, positional handling and training objective. A shape projection would not convert one model into the other.

The safe integration is a separate semantic-memory subsystem:

1. BGE encodes memory records and user queries into normalized 512-dimensional vectors.
2. Semantic retrieval ranks memory records by cosine similarity.
3. The retrieved source text is passed to the VANTHEX generative model as untrusted evidence.
4. The generative model remains responsible for language understanding, reasoning and response generation.

## Runtime setup

Place the uploaded GGUF file on the deployment host, for example at `models/embeddings/bge-small-zh-v1.5-q8_0.gguf`. The file itself has not been copied into this Git repository; the path is an operator-managed deployment artifact.

Install a `llama-cpp-python` build compatible with the host and its CPU/GPU configuration. Then:

~~~python
from vanthex_algorithm.runtime import (
    GGUFTextEmbedder, MemoryStore, SemanticMemoryRetriever,
    MemoryAwareAssistant, VanthexAssistant, RuntimeConfig, Conversation,
)

encoder = GGUFTextEmbedder(
    "models/embeddings/bge-small-zh-v1.5-q8_0.gguf",
    n_ctx=512,
)
store = MemoryStore("./state/vanthex-memory.sqlite3")
retriever = SemanticMemoryRetriever(store, encoder, namespace="project")
llm = VanthexAssistant(RuntimeConfig(model_id="/models/instruct-checkpoint")).load()
agent = MemoryAwareAssistant(
    llm, store, namespace="project", semantic_retriever=retriever,
)
reply = agent.reply(Conversation(), "检索与记忆模块现在如何工作？")
print(reply.answer)
~~~

The example requires a separate instruction-tuned generative checkpoint for `VanthexAssistant`. BGE does not replace it.

## Important validation gates

- Confirm the exact GGUF file hash on the deployment host.
- Confirm the installed llama.cpp build recognizes this GGUF architecture and returns 512-dimensional embeddings. Some builds may reject an unsupported GGUF architecture; do not silently fall back to random vectors.
- Run a Chinese semantic-retrieval smoke test and compare nearest-neighbor results against a small labeled set.
- The current retriever caches vectors in process memory and rebuilds missing/changed records in batches. It is suitable for a prototype, not a large-scale vector database.
- No BGE model execution or GPU benchmark has been performed in this repository session yet.

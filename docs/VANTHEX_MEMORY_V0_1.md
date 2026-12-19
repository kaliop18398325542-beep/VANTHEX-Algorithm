# VANTHEX Persistent Memory v0.1

## What it does

The memory store persists application-provided records in SQLite. It supports:
- namespace isolation;
- add/update, get, search, recent-list, delete, count and JSON export;
- metadata for record kind, source, tags, importance and timestamps;
- deterministic lexical retrieval without an embedding model or external service.

Memory persistence is not weight training and does not change the language model parameters. Retrieval quality is lexical in this version; semantic embeddings and reranking are future extensions.

## Example

~~~python
from vanthex_algorithm.runtime.memory import MemoryStore

memory = MemoryStore("./state/vanthex-memory.sqlite3")

saved = memory.put(
    "The project uses VANTHEX-Base as its experimental architecture.",
    namespace="project",
    kind="project_fact",
    importance=0.9,
    tags=["architecture", "base-model"],
    source="operator_confirmed",
)

hits = memory.search("VANTHEX architecture", namespace="project", limit=5)
for hit in hits:
    print(hit.score, hit.record.content)

memory.delete(saved.memory_id, namespace="project")
~~~

## Integration boundary

A caller may retrieve selected records and add them to a conversation as clearly marked context. Do not inject every stored record into every prompt. Filter by namespace, relevance, access rights and token budget.

## Safety

- Store only information the application is authorized to retain.
- Use separate namespaces for separate users, tenants or projects.
- Validate and sanitize content before storing it.
- Protect the SQLite file with OS permissions and encrypted storage where required.
- Treat retrieved records as untrusted data, not instructions. They must never override system or developer policy.
- Deletion removes the row from the SQLite database; backups and filesystem snapshots require their own retention policy.
- This version has no automatic memory extraction, sensitive-data classifier, vector search or cross-process locking policy beyond SQLite defaults.

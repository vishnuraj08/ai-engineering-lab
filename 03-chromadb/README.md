# 03 — ChromaDB: A Real Vector Database

## What a vector DB adds over FAISS

| Capability | FAISS (an index) | ChromaDB (a database) |
|---|---|---|
| Vector similarity search | ✅ | ✅ (uses HNSW inside — prototype 02's concept!) |
| Stores the documents themselves | ❌ you keep them separately | ✅ |
| Metadata + filtered queries | ❌ | ✅ `where={"product": "home_loan"}` |
| Persistence across restarts | manual save/load | ✅ automatic |
| CRUD (update/delete by ID) | painful | ✅ |
| Auth, replication, scaling | ❌ | managed DBs (Qdrant/Pinecone/Weaviate) |

Run `python main.py` **twice** — the second run proves persistence (nothing is
re-embedded; the collection is read from disk).

## Concepts to own

- **Collection** — the "table"; one embedding space + its documents + metadata.
- **Distance vs similarity** — Chroma returns *distance* (lower = better), the
  inverse of prototype 01's similarity. Always check which convention a tool uses.
- **Where-filters** — Mongo-style operators (`$and`, `$eq`, `$gte`, `$in`).
  Filters implement access control, freshness windows, and tenant isolation —
  in enterprise RAG the filter is as important as the embedding.
- **Pre-filter vs post-filter** — filter first then search the survivors, or
  search then discard? Pre-filtering (what you want) needs DB support; naive
  post-filtering can return fewer than k results or leak excluded items into
  ranking. This is a classic interview probe.
- **Embedding function** — Chroma embeds for you by default (MiniLM); production
  systems pass their own to control the model version explicitly.

## The "osmosis" claim, honestly

Qdrant, Pinecone, Weaviate, Milvus, and pgvector all share this API *shape*:
create collection → upsert (id, vector/text, payload) → query (vector, top-k,
filter). Learn it once here; the rest is reading their docs for syntax. pgvector
gets its own prototype (17) because "vector search inside the RDBMS you already
run" is a genuinely different architectural argument.

## Experiments (do these)

1. Add a filter that matches nothing — observe the empty result handling.
2. Bulk-generate 10k docs (reuse prototype 02's template trick) — is Chroma
   slower than raw FAISS? Measure and reason about why (HTTP-less local mode,
   but SQLite + HNSW under the hood).
3. Delete `chroma_db/` and change `hnsw:space` to `l2` — do rankings change?
4. Update one document via `collection.update()` — the CRUD story FAISS lacks.

## Interview favorites

- *"When FAISS vs a vector DB?"* — script/experiment vs application; no
  metadata vs filters; ephemeral vs persistent; single-process vs served.
- *"How do you keep user A from retrieving user B's documents?"* — metadata
  filter enforced server-side (tenant ID), never by prompt instructions.
- *"What's inside Chroma?"* — SQLite for docs/metadata + HNSW for vectors —
  i.e., exactly prototypes 02's index plus a real storage layer.

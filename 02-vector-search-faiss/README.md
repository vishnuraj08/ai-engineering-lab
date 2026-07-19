# 02 — Vector Search with FAISS

## The problem this solves

Prototype 01 compared a query to 5 vectors with a loop. That's O(N) per query —
fine for 5, hopeless for 5 million. FAISS gives you data structures that make
nearest-neighbor search fast, at the cost of a new concept: **approximate** search
and its metric, **recall**.

## The three index types (know these cold)

| Index | How it works | Query cost | Recall | When to use |
|---|---|---|---|---|
| `IndexFlatIP/L2` | Brute-force scan of every vector | O(N) | 1.0 (exact) | < ~100k vectors — which is *most* department-level use cases |
| `IndexIVFFlat` | K-means partitions space into `nlist` cells; query searches only `nprobe` nearest cells | ~O(N·nprobe/nlist) | tunable via `nprobe` | Large corpora, memory-tight, batch workloads |
| `IndexHNSWFlat` | Multi-layer "skip-list" graph of neighbors, walked greedily from an entry point | ~O(log N) | high, tunable via `M`/`efSearch` | The default choice for large low-latency search (what most vector DBs use internally) |

Key vocabulary:
- **Recall@k** — of the true top-k (per exact search), what fraction did the
  approximate index return? The speed/recall trade-off IS the field.
- **Training (IVF)** — running k-means to place the cell centroids. Needs a
  representative vector sample *before* `add()`. Flat and HNSW need no training.
- **Normalize-then-inner-product** — L2-normalize vectors so IP == cosine.
  You'll see this trick in every production FAISS codebase.

## Dense retrieval lineage (context for interviews)

- **DPR** (Dense Passage Retrieval, Facebook 2020) — the paper that made
  *two-tower* retrieval mainstream: one BERT encodes the **query**, a *different*
  BERT encodes the **passage**; trained so matching pairs get high dot products.
- **RetriBERT** (Facebook 2020) — a compact bi-encoder in the same family, used in
  HuggingFace's long-form QA demo. **The architecture is now deprecated in
  `transformers`** (moved to legacy, removed from recent releases) — know what it
  was, don't build on it.
- **Today** — sentence-transformers/BGE/GTE collapsed the two towers into one
  shared model; the **E5 family** kept a lightweight asymmetry via `"query: "` /
  `"passage: "` prefixes (try it in prototype 01's CONFIG). Cross-encoders
  (prototype 06) are the accuracy-focused counterpoint.

Optional hands-on: `facebook/dpr-question_encoder-single-nq-base` +
`facebook/dpr-ctx_encoder-single-nq-base` are still fully supported if you want to
feel true two-tower retrieval.

## Experiments (do these)

1. `IVF_NPROBE = 1`, then `8`, then `32` — watch the recall column climb toward 1.0.
2. `HNSW_M = 8` vs `64` — recall and build time both move.
3. `N_DOCS = 20000` — now the Flat index's O(N) starts to hurt.
4. Measured on this machine (5,000 docs, CPU, Jul 2026):

```
Index         Query time    Recall@5    Notes
FlatIP            1.68 ms   1.00        exact, O(N) scan
IVFFlat           0.28 ms   1.00        nlist=64 nprobe=8
HNSW              0.27 ms   1.00        M=32
```

At 5k docs the approximate indexes are already ~6x faster and haven't sacrificed
recall yet — shrink `IVF_NPROBE` to 1 to watch recall drop below 1.0. (Also note
the deduplication lesson baked into `build_corpus`: exact-duplicate texts produce
identical vectors, which silently corrupts recall math — dedupe before indexing.)

## Interview favorites

- *"Flat vs IVF vs HNSW?"* → exact-scan vs partition-and-probe vs graph-walk; the
  answer must mention recall as the price of speed.
- *"What does training an IVF index mean?"* → k-means for centroids; why Flat/HNSW
  don't need it.
- *"When is brute force the right answer?"* → small corpora: simpler, exact, no
  tuning. Engineering judgment beats reflexive complexity.
- *"What was RetriBERT?"* → early two-tower dense retriever, now deprecated;
  concept lives on in DPR/E5/modern bi-encoders.

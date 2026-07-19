# 05 — Hybrid Search

## Why one search paradigm is never enough

| | BM25 (lexical) | Dense vectors (semantic) |
|---|---|---|
| Exact identifiers ("PMAY-U 2.0", "RBI/2025-26/104", account numbers) | ✅ nails them | ❌ identifiers have no "meaning" to embed |
| Synonyms / paraphrase ("elderly" → "senior citizens") | ❌ zero token overlap = zero score | ✅ that's the whole point of embeddings |
| Rare domain terms the embedder never saw in training | ✅ just tokens | ⚠️ unreliable |
| Needs training/models? | No — pure statistics | Yes — an embedding model |

Banking corpora are FULL of exact tokens (scheme names, circular numbers, product
codes) *and* conversational customer queries — which is precisely why enterprise
search is hybrid by default (Azure AI Search, OpenSearch, Elastic, Weaviate all
ship hybrid modes).

## Reciprocal Rank Fusion (RRF)

`RRF_score(doc) = Σ over systems 1/(K + rank)` with K≈60.

The subtle-but-crucial design choice: it fuses **ranks, not scores**. A BM25
score of 12.4 and a cosine similarity of 0.83 are on incomparable scales —
normalizing scores is fragile, but "you were 2nd in one list and 5th in the
other" is always comparable. ~15 lines of code, no tuning needed. This is the
same trick used to merge results in federated/multi-index search.

## The debugging story baked into this prototype (read `main.py`'s comments)

The first version of this demo **failed its own point**: the fused ranking
demoted the correct doorstep-banking doc below junk. Two real-world bugs caused
it, both now fixed in code with comments:

1. **Fusing full rankings instead of candidate lists.** BM25 gives score 0 to
   every doc when nothing matches — but `argsort` still "ranks" them, and those
   arbitrary ranks earned RRF votes that outvoted the vector signal. Fix: each
   system contributes only its top-N *nonzero* candidates (`CANDIDATES_PER_SYSTEM`),
   exactly like production engines fuse top-100 lists.
2. **Naive tokenization.** With plain `.split()`, the query matched irrelevant
   docs purely on stopwords ("to", "can"). Fix: punctuation stripping + a
   stopword list. Lexical search quality *is* tokenization quality.

This "the demo broke and the fix is the lesson" sequence is worth retelling in
an interview — it shows you've actually operated hybrid retrieval, not just
diagrammed it.

## Experiments (do these)

1. `RRF_K = 5` vs `600` — watch how much the #1 ranks dominate vs flatten.
2. `WEIGHT_BM25 = 2.0` — simulate an ID-heavy corpus preference.
3. Add a query with a typo ("PMYA-U") — which system degrades more gracefully?
4. Replace naive `.split()` tokenization with lowercase + punctuation stripping —
   does BM25 improve?

## Interview favorites

- *"Where does keyword search beat semantic search?"* — exact identifiers, rare
  tokens, out-of-vocabulary domain terms; and it's cheap and explainable.
- *"Why fuse ranks instead of scores?"* — scores are scale-incomparable across
  systems; ranks are always comparable.
- *"What is BM25 actually computing?"* — saturating term frequency × inverse
  document frequency × length normalization; no semantics whatsoever.
- *"How would you tune the hybrid balance?"* — measure per-query-type recall on
  an eval set (prototype 11's discipline), then set weights — don't guess.

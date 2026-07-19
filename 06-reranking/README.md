# 06 — Reranking with a Cross-Encoder

## Bi-encoder vs cross-encoder (the architecture answer)

```
BI-ENCODER (stage 1 — recall)          CROSS-ENCODER (stage 2 — precision)

query → [model] → vec_q                 "query [SEP] document" → [model] → score
doc   → [model] → vec_d
score = cos(vec_q, vec_d)              full attention BETWEEN query & doc words

docs pre-embedded once, offline        nothing precomputable — N passes per query
search millions in ms                  scoring 20 pairs ≈ tens/hundreds of ms
misses fine interactions               catches negations, entity binding,
(negation, which number belongs         "no-penalty" vs "penalty"
 to which entity)
```

Two-stage retrieval = cheap recall then expensive precision. Every serious RAG
system ships this shape; the rerankers differ (BGE, Cohere/Jina APIs, FlashRank),
the architecture doesn't.

## Why the demo corpus is full of "penalty" docs

Distractors that share vocabulary with the query are exactly where bi-encoder
similarity gets fuzzy — five docs talk about penalties/charges, only one is about
prepaying a *floating-rate home loan*. Watch the cross-encoder separate them.

## The knob that matters: candidate count

Stage 2 can only fix the ordering of what stage 1 hands it. If the true answer
isn't in the top-`CANDIDATES`, reranking cannot rescue it (**recall ceiling**).
More candidates = higher ceiling + linearly more latency. Measure, don't guess
(prototype 11 gives you the measuring tools).

## Observed results (measured on this machine, CPU, Jul 2026)

Query: *"will I be charged if I pay off my floating rate home loan early"*

| Stage | Top result | Score separation | Latency |
|---|---|---|---|
| Bi-encoder (stage 1) | ✅ right doc, but scores are fuzzy | 0.678 vs 0.571 vs 0.525 — distractors crowd close | 19 ms (whole corpus) |
| Cross-encoder (stage 2) | ✅ right doc, decisively | **+2.59 vs −4.21** — the fixed-rate distractor is confidently rejected | 74 ms (8 pairs) |
| FlashRank | ✅ right doc | 0.975 vs 0.001 | 22 ms (8 pairs) |

The story in one line: the bi-encoder *finds* the neighborhood, the
cross-encoder *reads* the candidates — note how it understands that
"zero prepayment penalty" ANSWERS the charge question while "2 percent
prepayment penalty (fixed-rate)" is about the wrong product, something cosine
proximity alone kept blurry. And reranking just 8 docs already cost 4x the
full-corpus retrieval — the two-stage economics in miniature.

## Experiments (do these)

1. `CANDIDATES = 3` — does the true answer still make it into stage 2?
2. Swap `CROSS_ENCODER_MODEL` to `"BAAI/bge-reranker-base"` — accuracy vs latency.
3. Add a document that contradicts doc 1 ("floating loans carry a 1% prepayment
   fee") — how do the two stages each handle the conflict?
4. Time FlashRank vs the full cross-encoder on 20 candidates.

## Interview favorites

- *"Why not cross-encode the whole corpus?"* — O(N) forward passes per query;
  nothing is precomputable. The two-stage design IS the answer.
- *"Bi- vs cross-encoder in one sentence?"* — separate encodings compared vs
  joint attention over the pair.
- *"What does reranking actually fix?"* — fine-grained relevance the bi-encoder
  blurs: negation, attribute binding, near-duplicate distractors.
- *"Where do hosted rerankers fit?"* — Cohere/Jina rerank = this stage as an
  API; FlashRank = this stage distilled for CPU.

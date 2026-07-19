# 01 — Embeddings Playground

## What is an embedding?

An embedding model turns a piece of text into a fixed-length vector of numbers
(here: 384 dimensions) such that **texts with similar meaning end up close together
in vector space** — even when they share no words.

`"I want money to buy a flat"` and `"Home Loan: finance the purchase of a house"`
have zero keywords in common, but their vectors are close. That is the entire
trick behind semantic search and RAG.

## What the script shows

1. Encodes 5 bank-product descriptions and 3 customer queries with
   `all-MiniLM-L6-v2` (a 22M-parameter sentence-transformer).
2. Computes **cosine similarity** between every query and every product.
3. Ranks products per query — the right product wins despite no keyword overlap.

```bash
pip install -r requirements.txt
python main.py
```

## Concepts worth knowing cold

- **Cosine similarity** = dot product of normalized vectors. Measures the *angle*
  between vectors, ignoring their length. The standard metric for text embeddings.
- **Bi-encoder**: query and document are embedded *independently*, then compared.
  Fast (documents can be pre-embedded), but less accurate than a cross-encoder
  (see prototype 06).
- **Dimensions**: MiniLM = 384, OpenAI `text-embedding-3-small` = 1536,
  BGE-large = 1024. More dimensions ≠ automatically better; benchmark on
  [MTEB](https://huggingface.co/spaces/mteb/leaderboard) for your task.
- **Model families you'll hear about**: BGE (BAAI), E5 (Microsoft), GTE (Alibaba),
  Jina, OpenAI/Cohere APIs. All are drop-in swaps for the `MODEL_NAME` in this script.

## Observed results (measured on this machine, Jul 2026)

| Query | all-MiniLM-L6-v2 | BAAI/bge-small-en-v1.5 |
|---|---|---|
| "I want money to buy a flat" | ✅ Home Loan (0.44) | ✅ Home Loan (0.70) |
| "need funds urgently for my sister's wedding" | ⚠️ FD 0.213 vs PL 0.212 — a coin flip | ⚠️ FD 0.581 vs PL 0.580 — still a coin flip |
| "where can I keep my savings safely and earn interest" | ❌ Personal Loan above Fixed Deposit | ✅ Fixed Deposit first |

Two honest lessons the demo teaches beyond the happy path:

1. **Model quality is real**: BGE fixes the savings query MiniLM gets wrong, and
   separates scores much more confidently (0.70 vs 0.44 for the right match).
2. **Retrieval alone has limits**: "urgent funds for a wedding" ties Fixed Deposit
   with Personal Loan in *both* models — the query shares surface-meaning with
   "money" concepts generally. Fixing this class of problem is what hybrid search
   (05) and reranking (06) are for. Bi-encoder similarity is a first pass, not
   a final answer.

## Interview favorites

- *"How does semantic search differ from keyword search?"* — keyword search matches
  tokens (fails on synonyms/paraphrase); semantic search matches meaning via
  embedding proximity. Production systems combine both (prototype 05: hybrid search).
- *"Why normalize vectors before dot product?"* — it makes dot product equal cosine
  similarity, so document length doesn't inflate scores.
- *"Can you compare embeddings from two different models?"* — No. Each model defines
  its own vector space; vectors are only comparable within one model.

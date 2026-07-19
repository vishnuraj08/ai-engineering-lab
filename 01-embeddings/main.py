"""
=============================================================================
PROTOTYPE 01 — EMBEDDINGS PLAYGROUND
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    An embedding model turns text into a fixed-length vector of numbers such
    that texts with similar MEANING end up close together in vector space —
    even when they share zero words.

    "I want money to buy a flat"  and  "Home Loan: finance a house purchase"
    have no keywords in common, but their vectors are neighbors. That single
    trick is the foundation of semantic search, RAG, clustering, and
    recommendations.

WHAT THE SCRIPT DOES:
    1. Embeds 5 bank-product descriptions ("the knowledge base").
    2. Embeds 3 customer queries (deliberately phrased with NO shared keywords).
    3. Computes cosine similarity between every query and every product.
    4. Ranks products per query — the right product wins on meaning alone.

RUN IT:
    pip install -r requirements.txt
    python main.py        (first run downloads the model, ~90 MB)
=============================================================================
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# =============================================================================
# CONFIG — every knob lives here; change values, re-run, observe
# =============================================================================

# Which embedding model to use. All are drop-in swaps — re-run and compare!
#   "all-MiniLM-L6-v2"        → 22M params, 384 dims, fast, the default workhorse
#   "BAAI/bge-small-en-v1.5"  → 33M params, 384 dims, stronger retrieval quality
#   "intfloat/e5-small-v2"    → NOTE: E5 needs "query: " / "passage: " prefixes
#                               (see USE_E5_PREFIXES below) — an early example of
#                               ASYMMETRIC retrieval: queries and documents are
#                               treated differently, the modern lightweight
#                               descendant of two-tower models like DPR/RetriBERT.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# E5-family models were trained with these prefixes; without them quality drops.
# Set True automatically-ish when you swap to an e5 model above.
USE_E5_PREFIXES = EMBEDDING_MODEL.startswith("intfloat/e5")

# How many top matches to print per query.
TOP_N = 3

# How many vector dimensions to print as a peek (just for display).
PEEK_DIMS = 5

# The "knowledge base": one-line descriptions of bank products.
PRODUCTS = [
    "Home Loan: finance the purchase or construction of a house at floating rates",
    "Personal Loan: unsecured credit for any purpose, quick disbursal, higher interest",
    "Auto Loan: finance a new or used car with the vehicle as collateral",
    "Fixed Deposit: park surplus money for a fixed tenure at a guaranteed rate",
    "Credit Card: revolving credit line for daily spending with a monthly bill",
]

# Customer queries. Deliberately share NO obvious keywords with the products —
# that's the whole point: keyword search would fail on every one of these.
QUERIES = [
    "I want money to buy a flat",
    "need funds urgently for my sister's wedding",
    "where can I keep my savings safely and earn interest",
]

# =============================================================================
# THE MATH — cosine similarity, the standard metric for text embeddings
# =============================================================================


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity = dot product of L2-normalized vectors.

    WHY NORMALIZE? It removes vector length from the equation and measures
    only the ANGLE between vectors. Without it, longer texts (bigger norms)
    would score higher just for being long — a bias, not a signal.

    Range: -1 (opposite meaning) to +1 (identical meaning).
    In practice most sentence pairs land in the 0.2–0.9 band.
    """
    a_norm = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=-1, keepdims=True)
    # (n_queries, dims) @ (dims, n_products) → (n_queries, n_products) score matrix
    return a_norm @ b_norm.T


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # E5-style models distinguish the two SIDES of retrieval:
    # the short question ("query: ...") vs the stored text ("passage: ...").
    products = [f"passage: {p}" for p in PRODUCTS] if USE_E5_PREFIXES else PRODUCTS
    queries = [f"query: {q}" for q in QUERIES] if USE_E5_PREFIXES else QUERIES

    # .encode() runs the transformer and returns one vector per input text.
    # This is the ONLY "AI" step in the file — everything after is plain math.
    product_vecs = model.encode(products)
    query_vecs = model.encode(queries)

    print(f"\nEach text became a vector of {product_vecs.shape[1]} numbers.")
    print(f"First {PEEK_DIMS} dims of product 1: {np.round(product_vecs[0][:PEEK_DIMS], 3)}")

    scores = cosine_similarity(query_vecs, product_vecs)

    for qi, query in enumerate(QUERIES):
        print(f"\nQuery: {query!r}")
        # argsort ascending → negate scores to rank best-first.
        ranked = np.argsort(-scores[qi])
        for rank, pi in enumerate(ranked[:TOP_N], start=1):
            name = PRODUCTS[pi].split(":")[0]
            print(f"  {rank}. {name:15s} similarity={scores[qi][pi]:.3f}")

    print(
        "\nNOTE: keyword search would fail every query above"
        " ('flat', 'wedding', 'savings' appear in no product text)."
        " Meaning matched; words didn't. That's embeddings."
    )


if __name__ == "__main__":
    main()

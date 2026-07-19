"""
=============================================================================
PROTOTYPE 02 — VECTOR SEARCH WITH FAISS
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    Prototype 01 compared a query against 5 vectors in a loop. Real systems
    search MILLIONS. FAISS (Facebook AI Similarity Search) is the standard
    library for that, and it offers a fundamental trade-off:

        EXACT search   → always the true best matches, but O(N) per query
        APPROX search  → near-instant, but may miss some true matches ("recall")

    This script builds THREE indexes over the same synthetic banking corpus
    and prints a speed-vs-recall comparison table:

        IndexFlatIP   → exact brute force (the ground truth)
        IndexIVFFlat  → partitions space into NLIST cells, searches only
                        NPROBE of them (like searching only nearby postcodes)
        IndexHNSWFlat → navigable graph of neighbors, walked greedily
                        (state of the art for most workloads)

RUN IT:
    pip install -r requirements.txt
    python main.py
=============================================================================
"""

import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# =============================================================================
# CONFIG
# =============================================================================

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Corpus size. 5,000 is enough to SEE the speed gap; try 20000 to feel it.
N_DOCS = 5000

# How many results to retrieve per query.
TOP_K = 5

# --- IVF knobs ---------------------------------------------------------------
# NLIST: how many cells ("postcodes") to partition the vector space into.
# Rule of thumb: ~sqrt(N_DOCS).
IVF_NLIST = 64
# NPROBE: how many nearby cells to actually search at query time.
# THE key IVF knob: 1 = fastest/worst recall, NLIST = exact-but-slow.
# Try 1, then 8, then 32 and watch the recall column change.
IVF_NPROBE = 8

# --- HNSW knobs --------------------------------------------------------------
# M: how many graph neighbors each vector keeps. More = better recall,
# more memory, slower build. Typical: 16–64.
HNSW_M = 32

# Queries to demo with (phrased so keyword match would struggle).
DEMO_QUERIES = [
    "I need a loan to purchase an apartment in Mumbai",
    "what interest do I earn if I lock my money for two years",
]

# Templates to generate a synthetic banking corpus (products x cities x variants).
PRODUCTS = ["home loan", "personal loan", "auto loan", "fixed deposit",
            "credit card", "education loan", "gold loan", "current account"]
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Pune",
          "Hyderabad", "Ahmedabad", "Jaipur", "Lucknow"]
TEMPLATES = [
    "Customer in {city} asked about {product} eligibility and required documents",
    "Branch {city} processed a {product} application with standard verification",
    "Query on {product} interest rates received from a {city} resident",
    "A {city} customer wants to prepay their {product} before tenure ends",
    "Complaint about {product} processing delay registered at {city} branch",
    "{product} sanctioned for a salaried applicant from {city} within three days",
    "Relationship manager in {city} cross-sold a {product} to an existing customer",]


# =============================================================================
# HELPERS
# =============================================================================


def build_corpus(n: int) -> list[str]:
    """Deterministically generate n varied banking sentences from templates.

    Each sentence gets a random amount + tenure appended so every document is
    UNIQUE. Without this, template collisions create exact-duplicate texts →
    identical vectors → the top-k is one sentence repeated five times, and
    recall@k becomes meaningless (which duplicate "won" is arbitrary).
    Lesson for real corpora too: dedupe before indexing.
    """
    rng = np.random.default_rng(seed=42)  # seeded → same corpus every run
    corpus = []
    for _ in range(n):
        t = TEMPLATES[rng.integers(len(TEMPLATES))]
        sentence = t.format(product=PRODUCTS[rng.integers(len(PRODUCTS))],
                            city=CITIES[rng.integers(len(CITIES))])
        amount = rng.integers(2, 96)   # lakhs
        tenure = rng.integers(1, 31)   # years
        corpus.append(f"{sentence}, amount {amount} lakh, tenure {tenure} years")
    return corpus


def timed_search(index: faiss.Index, query_vecs: np.ndarray, k: int):
    """Run a search and return (ids, seconds). FAISS returns (scores, ids)."""
    start = time.perf_counter()
    _, ids = index.search(query_vecs, k)
    return ids, time.perf_counter() - start


def recall_vs_exact(approx_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    """Recall@k: what fraction of the TRUE top-k did the approx index find?

    This is THE metric for approximate search: speed is worthless if the
    right documents aren't in the results.
    """
    hits = sum(len(set(a) & set(e)) for a, e in zip(approx_ids, exact_ids))
    return hits / exact_ids.size


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print(f"Generating {N_DOCS} synthetic banking sentences...")
    corpus = build_corpus(N_DOCS)

    print(f"Embedding corpus with {EMBEDDING_MODEL} (CPU, ~30-60s)...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    vecs = model.encode(corpus, show_progress_bar=True, batch_size=64)
    # Normalize so that INNER PRODUCT == COSINE SIMILARITY (see prototype 01).
    # FAISS's "IP" indexes compute raw dot products; normalizing first makes
    # them cosine — the standard trick you'll see in every FAISS codebase.
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    dims = vecs.shape[1]

    query_vecs = model.encode(DEMO_QUERIES)
    query_vecs = query_vecs / np.linalg.norm(query_vecs, axis=1, keepdims=True)

    # --- 1) EXACT: IndexFlatIP — brute force, the ground truth ---------------
    flat = faiss.IndexFlatIP(dims)
    flat.add(vecs)                       # Flat needs no training — it just stores
    exact_ids, flat_t = timed_search(flat, query_vecs, TOP_K)

    # --- 2) IVF: partition, then probe a few cells ---------------------------
    quantizer = faiss.IndexFlatIP(dims)  # used to assign vectors to cells
    ivf = faiss.IndexIVFFlat(quantizer, dims, IVF_NLIST, faiss.METRIC_INNER_PRODUCT)
    # "Training" = running k-means to find the NLIST cell centroids.
    # This is why IVF needs a representative sample BEFORE adding vectors.
    ivf.train(vecs)
    ivf.add(vecs)
    ivf.nprobe = IVF_NPROBE
    ivf_ids, ivf_t = timed_search(ivf, query_vecs, TOP_K)

    # --- 3) HNSW: graph walk -------------------------------------------------
    hnsw = faiss.IndexHNSWFlat(dims, HNSW_M, faiss.METRIC_INNER_PRODUCT)
    hnsw.add(vecs)                       # graph is built incrementally on add
    hnsw_ids, hnsw_t = timed_search(hnsw, query_vecs, TOP_K)

    # --- Comparison table (this table goes in the README) --------------------
    print(f"\n{'Index':<14}{'Query time':<14}{'Recall@'+str(TOP_K):<12}Notes")
    print("-" * 66)
    rows = [
        ("FlatIP",  flat_t, 1.0,                                "exact, O(N) scan"),
        ("IVFFlat", ivf_t,  recall_vs_exact(ivf_ids, exact_ids), f"nlist={IVF_NLIST} nprobe={IVF_NPROBE}"),
        ("HNSW",    hnsw_t, recall_vs_exact(hnsw_ids, exact_ids), f"M={HNSW_M}"),
    ]
    for name, t, rec, note in rows:
        print(f"{name:<14}{t*1000:>8.2f} ms   {rec:<12.2f}{note}")

    # --- Show actual results for one query -----------------------------------
    q = 0
    print(f"\nTop-{TOP_K} for: {DEMO_QUERIES[q]!r}  (exact index)")
    for rank, di in enumerate(exact_ids[q], start=1):
        print(f"  {rank}. {corpus[di]}")

    print(
        "\nTAKEAWAY: at this corpus size even exact search is fast; approximate\n"
        "indexes earn their complexity at ~100k+ vectors. Knowing WHEN you don't\n"
        "need them is as valuable as knowing how to tune them."
    )


if __name__ == "__main__":
    main()

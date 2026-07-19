"""
=============================================================================
PROTOTYPE 06 — RERANKING WITH A CROSS-ENCODER
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    Retrieval quality has TWO stages because there are TWO kinds of encoder:

      BI-ENCODER (prototypes 01-05)
        embed(query) and embed(doc) SEPARATELY, compare vectors.
        Docs can be pre-embedded once → search millions in milliseconds.
        But the model never sees query and doc TOGETHER, so it misses
        fine-grained interactions ("no-penalty" vs "penalty", negations,
        which entity the numbers belong to).

      CROSS-ENCODER (this prototype)
        feed "query [SEP] doc" through the model AS A PAIR → one relevance
        score. Full attention between every query word and every doc word →
        much more accurate. But nothing can be precomputed: scoring N docs
        costs N full model passes. You cannot run it over a corpus.

    So production systems do BOTH:
        Stage 1: bi-encoder retrieves top-20 candidates (cheap RECALL)
        Stage 2: cross-encoder re-scores those 20 (expensive PRECISION)

WHAT THE SCRIPT DOES:
    Retrieves top candidates with a bi-encoder, reranks with a cross-encoder,
    and prints before/after rankings + per-stage latency. Optionally swaps
    in FlashRank (a distilled reranker built for CPU speed).

RUN IT:
    pip install -r requirements.txt
    python main.py
=============================================================================
"""

import time

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

# =============================================================================
# CONFIG
# =============================================================================

# Stage-1 retriever (bi-encoder) — same family as prototypes 01-05.
BI_ENCODER_MODEL = "all-MiniLM-L6-v2"

# Stage-2 reranker (cross-encoder). Swaps to try:
#   "cross-encoder/ms-marco-MiniLM-L-6-v2"  → classic, fast, English (default)
#   "BAAI/bge-reranker-base"                → stronger, larger (~1.1GB download)
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# How many candidates stage 1 hands to stage 2. THE key knob:
# bigger = better chance the true answer is in the candidate set (recall),
# but linearly more cross-encoder compute (latency).
CANDIDATES = 8

# Final results to show after reranking.
TOP_K = 3

# Set True to ALSO run FlashRank — a distilled cross-encoder using ONNX,
# built for CPU latency (~4MB model). Same two-stage idea, fraction of cost.
USE_FLASHRANK = True

# Corpus crafted with DISTRACTORS: several docs share vocabulary with the
# query (penalty, charge, rate, loan) but only one truly answers it. This is
# exactly where bi-encoder rankings get fuzzy and cross-encoders shine.
CORPUS = [
    "Floating-rate home loans can be prepaid at any time with zero prepayment penalty",
    "Fixed-rate home loans attract a prepayment penalty of 2 percent within the lock-in period",
    "Late EMI payments incur a penal charge of 500 rupees plus GST per instance",
    "The penalty for premature fixed deposit withdrawal is a 1 percent rate reduction",
    "Home loan interest rates start at 8.4 percent for salaried applicants",
    "Personal loan foreclosure is allowed after 12 EMIs with a 3 percent charge",
    "Cheque bounce charges are 350 rupees for savings accounts",
    "Home loan processing fees are non-refundable once the sanction letter is issued",
    "Gold loan interest is charged monthly on the outstanding principal",
    "Credit card late payment fees depend on the outstanding balance slab",
]

# The query: about prepaying a FLOATING home loan. Docs 2, 3, 4, 6 are
# penalty-flavored distractors; doc 1 is the true answer.
QUERY = "will I be charged if I pay off my floating rate home loan early"


# =============================================================================
# STAGE 1 — bi-encoder retrieval (recall-oriented)
# =============================================================================


def retrieve(query: str, model: SentenceTransformer,
             doc_vecs: np.ndarray, k: int):
    """Return (candidate_ids, seconds) using cosine similarity."""
    start = time.perf_counter()
    q = model.encode([query])
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    scores = (q @ doc_vecs.T)[0]
    ids = list(np.argsort(-scores))[:k]
    return ids, scores, time.perf_counter() - start


# =============================================================================
# STAGE 2 — cross-encoder rerank (precision-oriented)
# =============================================================================


def rerank(query: str, candidate_ids: list[int], cross: CrossEncoder):
    """Score each (query, doc) PAIR jointly and re-sort the candidates.

    Note the input shape: a list of PAIRS. That's the whole architectural
    difference — the model attends across query and document together.
    """
    start = time.perf_counter()
    pairs = [(query, CORPUS[i]) for i in candidate_ids]
    scores = cross.predict(pairs)  # one forward pass per pair — O(N) cost
    order = np.argsort(-scores)
    reranked = [candidate_ids[i] for i in order]
    return reranked, scores[order], time.perf_counter() - start


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print(f"Loading bi-encoder ({BI_ENCODER_MODEL}) "
          f"and cross-encoder ({CROSS_ENCODER_MODEL})...")
    bi = SentenceTransformer(BI_ENCODER_MODEL)
    cross = CrossEncoder(CROSS_ENCODER_MODEL)

    # Pre-embed the corpus — the bi-encoder's superpower: done ONCE, offline.
    doc_vecs = bi.encode(CORPUS)
    doc_vecs = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)

    print(f"\nQUERY: {QUERY!r}")

    # --- Stage 1 -------------------------------------------------------------
    cand_ids, bi_scores, t1 = retrieve(QUERY, bi, doc_vecs, CANDIDATES)
    print(f"\n--- Stage 1: bi-encoder top-{CANDIDATES} ({t1*1000:.1f} ms) ---")
    for pos, di in enumerate(cand_ids, start=1):
        print(f"  {pos}. (cos={bi_scores[di]:.3f}) {CORPUS[di][:64]}...")

    # --- Stage 2 -------------------------------------------------------------
    reranked, ce_scores, t2 = rerank(QUERY, cand_ids, cross)
    print(f"\n--- Stage 2: cross-encoder rerank ({t2*1000:.1f} ms) ---")
    for pos, (di, s) in enumerate(zip(reranked[:TOP_K], ce_scores), start=1):
        print(f"  {pos}. (score={s:.2f}) {CORPUS[di][:64]}...")

    # NOTE: console prints stick to ASCII — Windows terminals default to
    # cp1252 and characters like '→' crash print() with UnicodeEncodeError.
    print(f"\nLatency: retrieve={t1*1000:.1f} ms  rerank={t2*1000:.1f} ms  "
          f"-> reranking {len(cand_ids)} docs cost {t2/max(t1,1e-9):.0f}x the retrieval.\n"
          f"Now imagine cross-encoding a 1M-doc corpus per query. That's why\n"
          f"stage 1 exists.")

    # --- Optional: FlashRank — same idea, distilled for CPU speed ------------
    if USE_FLASHRANK:
        from flashrank import Ranker, RerankRequest
        ranker = Ranker()  # downloads a small (~4MB) ONNX cross-encoder
        req = RerankRequest(
            query=QUERY,
            passages=[{"id": i, "text": CORPUS[i]} for i in cand_ids],
        )
        start = time.perf_counter()
        results = ranker.rerank(req)
        t3 = time.perf_counter() - start
        print(f"\n--- FlashRank rerank ({t3*1000:.1f} ms) ---")
        for pos, r in enumerate(results[:TOP_K], start=1):
            print(f"  {pos}. (score={r['score']:.3f}) {CORPUS[r['id']][:64]}...")
        print("FlashRank = distilled cross-encoder on ONNX runtime: most of the\n"
              "accuracy, CPU-friendly latency. Cohere/Jina rerank APIs are the\n"
              "hosted version of this exact stage.")


if __name__ == "__main__":
    main()

"""
=============================================================================
PROTOTYPE 05 — HYBRID SEARCH (BM25 + VECTORS + RECIPROCAL RANK FUSION)
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    Neither search paradigm is enough alone:

      KEYWORD (BM25)   wins on EXACT TOKENS: scheme names, circular numbers,
                       IDs, rare words.  Fails on synonyms and paraphrase.
      VECTOR (dense)   wins on MEANING: paraphrased questions, synonyms.
                       Fails on exact identifiers it can't "understand"
                       (an account number has no semantics to embed).

    Production retrieval runs BOTH and FUSES the results. The standard fusion
    is Reciprocal Rank Fusion (RRF) — it combines RANKS, not scores, because
    BM25 scores and cosine similarities live on incomparable scales.

        RRF_score(doc) = Σ over systems  1 / (K + rank_in_that_system)

WHAT THE SCRIPT DOES:
    Runs two demo queries designed so that each system fails one of them,
    then shows the fused ranking rescuing both. Three columns, side by side.

RUN IT:
    pip install -r requirements.txt
    python main.py
=============================================================================
"""

import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# =============================================================================
# CONFIG
# =============================================================================

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# How many results to show per ranking column.
TOP_K = 4

# RRF constant K. 60 is the value from the original RRF paper and what most
# engines (e.g. OpenSearch) default to. Larger K = flattens the difference
# between rank 1 and rank 10 (more forgiving); smaller K = top ranks dominate.
RRF_K = 60

# Each system contributes only its top-N CANDIDATES to the fusion — not a
# ranking of the whole corpus. THIS MATTERS: BM25 gives score 0 to every doc
# when no token matches; "ranking" those zeros is arbitrary noise, and in RRF
# that noise can outvote the other system's genuine signal. (We learned this
# the hard way: fusing full rankings demoted the right answer in query 2.)
# Real engines fuse top-100 candidate LISTS for exactly this reason.
CANDIDATES_PER_SYSTEM = 5

# Per-system weights for fusion. Equal by default. If your corpus is full of
# IDs and codes, tilt toward BM25; if queries are conversational, tilt dense.
WEIGHT_BM25 = 1.0
WEIGHT_VECTOR = 1.0

# The corpus: bank FAQ/notice chunks. Note some contain EXACT identifiers
# (scheme names like "PMAY-U 2.0", circular numbers) — BM25 territory —
# while others describe concepts in prose — vector territory.
CORPUS = [
    "Under PMAY-U 2.0 interest subsidy scheme, first-time home buyers receive support on loans up to 25 lakh",
    "Circular RBI/2025-26/104 caps penal charges on loan accounts and bars penal interest capitalization",
    "Home loan borrowers may shift from floating to fixed rate once per year by paying a conversion fee",
    "Fixed deposits offer guaranteed returns with tenures from seven days to ten years",
    "Personal loans are unsecured and carry higher interest rates than secured products",
    "Education loans cover tuition and living expenses with repayment starting after the course ends",
    "The bank's doorstep banking service is available for senior citizens above seventy years",
    "KYC requires proof of identity and address such as Aadhaar, PAN, or passport",
    "Gold loans are sanctioned within hours against pledged ornaments at up to 75 percent of value",
    "A credit score above 750 gets you the best interest rates on most retail loans",
]

# Two queries, each designed to break one system:
QUERIES = [
    # 1) EXACT-TOKEN query: "PMAY-U 2.0" is an identifier. BM25 nails it;
    #    embeddings treat it as noise-ish subwords and often rank prose higher.
    "PMAY-U 2.0 subsidy details",
    # 2) PARAPHRASE query: no keyword overlap with the doorstep-banking doc
    #    ("elderly" vs "senior citizens", "come to my house" vs "doorstep").
    "can bank staff come to my house because I am elderly",
]


# Stopwords removed before BM25 scoring. WHY THIS MATTERS (found the hard
# way): with naive .split(), the query "can bank staff come TO my house..."
# matched irrelevant docs purely on "to"/"can" — giving them nonzero scores,
# candidate ranks, and RRF votes that demoted the RIGHT answer. Lexical
# search quality = tokenization quality. Real engines (Elastic, OpenSearch)
# apply stopword filters and stemming for exactly this reason.
STOPWORDS = {
    "a", "an", "and", "are", "am", "as", "at", "be", "because", "by", "can",
    "come", "do", "for", "from", "i", "if", "in", "is", "it", "may", "my",
    "of", "on", "or", "the", "to", "we", "what", "when", "will", "with", "you",
}


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stopwords.

    'The bank's doorstep-banking!' → ['bank', 's', 'doorstep', 'banking']
    Still no stemming ('banking' != 'bank' as full tokens) — an experiment
    below invites you to add it and measure the difference.
    """
    words = re.split(r"[^a-z0-9]+", text.lower())
    return [w for w in words if w and w not in STOPWORDS]


# =============================================================================
# THE THREE RANKERS
# =============================================================================


def bm25_ranking(query: str, bm25: BM25Okapi) -> list[int]:
    """Top BM25 candidates for this query (best first), ZEROS EXCLUDED.

    BM25 = TF-IDF's modern successor: rewards term frequency (saturating),
    rare terms, and shorter docs. Pure lexical — no notion of meaning.
    A doc with score 0 shares no tokens with the query: it is NOT a
    candidate, so it must not receive a rank (see CANDIDATES_PER_SYSTEM).
    Tokenization here is naive .lower().split(); real engines add stemming,
    stopwords, etc.
    """
    scores = bm25.get_scores(tokenize(query))
    ranked = [i for i in np.argsort(-scores) if scores[i] > 0]
    return ranked[:CANDIDATES_PER_SYSTEM]


def vector_ranking(query: str, model: SentenceTransformer,
                   doc_vecs: np.ndarray) -> list[int]:
    """Top vector candidates by cosine similarity — prototype 01's math.

    (Cosine rarely hits exactly zero, so here we just cap at top-N; a real
    system would also apply a minimum-similarity threshold.)
    """
    q = model.encode([query])
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    scores = (q @ doc_vecs.T)[0]
    return list(np.argsort(-scores))[:CANDIDATES_PER_SYSTEM]


def rrf_fuse(rankings: list[tuple[list[int], float]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion over any number of (ranking, weight) pairs.

    Works on RANK POSITIONS only — this is the crucial design choice:
    a doc that is rank 1 in one system and rank 8 in another gets
    1/(60+1) + 1/(60+8), comparable across systems by construction.
    """
    fused: dict[int, float] = {}
    for ranking, weight in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * (1.0 / (k + rank))
    return sorted(fused, key=fused.get, reverse=True)


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    print(f"Embedding {len(CORPUS)} docs with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    doc_vecs = model.encode(CORPUS)
    doc_vecs = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)

    # BM25 indexes tokenized docs once, up front (like embedding, but lexical).
    bm25 = BM25Okapi([tokenize(doc) for doc in CORPUS])

    for query in QUERIES:
        b_rank = bm25_ranking(query, bm25)
        v_rank = vector_ranking(query, model, doc_vecs)
        fused = rrf_fuse([(b_rank, WEIGHT_BM25), (v_rank, WEIGHT_VECTOR)])

        print("\n" + "=" * 74)
        print(f"QUERY: {query!r}\n")
        for title, ranking in [("BM25 (keyword)", b_rank),
                               ("Vector (semantic)", v_rank),
                               ("HYBRID (RRF fused)", fused)]:
            print(f"--- {title} ---")
            for pos, doc_id in enumerate(ranking[:TOP_K], start=1):
                print(f"  {pos}. {CORPUS[doc_id][:66]}...")
            print()

    print(
        "WHAT TO LOOK FOR:\n"
        "  Query 1: BM25 puts the PMAY-U doc first (exact-token win).\n"
        "  Query 2: vector search finds 'doorstep banking for senior citizens'\n"
        "           from 'elderly/house' (meaning, not tokens). BM25 only\n"
        "           connects via the weak 'bank' token - and only because\n"
        "           tokenization splits \"bank's\" into 'bank' + 's'.\n"
        "  HYBRID ranks well on BOTH - that's why real systems fuse."
    )


if __name__ == "__main__":
    main()

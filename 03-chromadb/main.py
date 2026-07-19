"""
=============================================================================
PROTOTYPE 03 — CHROMADB: A REAL VECTOR DATABASE
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    FAISS (prototype 02) is an INDEX — brilliant math, but it only stores
    vectors. You must keep the texts, metadata, and IDs alongside it yourself,
    and everything vanishes when the process exits.

    A vector DATABASE stores documents + metadata + vectors TOGETHER,
    persists them to disk, and lets you combine semantic search with
    structured filters:

        "chunks similar to this query"                     ← FAISS can do
        "...but only home-loan FAQs from 2025"             ← needs a DB

    ChromaDB is the simplest real vector DB — perfect for learning. The same
    concepts (collections, upsert, query, where-filters) transfer 1:1 to
    Qdrant, Pinecone, Weaviate, Milvus, and pgvector (prototype 17).

WHAT THE SCRIPT DOES:
    1. Creates a PERSISTENT collection on disk (survives restarts — proven).
    2. Adds banking FAQ chunks with metadata (product, year, doc_type).
    3. Queries three ways: pure semantic / + single filter / + compound filter.

RUN IT:
    pip install -r requirements.txt
    python main.py            (run it TWICE — see the persistence message)
=============================================================================
"""

from pathlib import Path

import chromadb

# =============================================================================
# CONFIG
# =============================================================================

# Where Chroma persists data on disk. Delete this folder to reset the demo.
PERSIST_DIR = str(Path(__file__).parent / "chroma_db")

# Collections are like tables. One collection = one embedding space.
COLLECTION_NAME = "bank_faqs"

# Chroma embeds documents FOR you using a built-in sentence-transformer
# (all-MiniLM-L6-v2 by default — the same model as prototypes 01/02).
# In production you often pass your own embedding function instead.

# How many results per query.
TOP_K = 3

# The corpus: FAQ-style chunks WITH METADATA. In RAG systems, metadata is
# what turns "search everything" into "search the right slice".
DOCUMENTS = [
    # (text, product, year, doc_type)
    ("Home loan applicants must submit salary slips for the last three months",
     "home_loan", 2025, "faq"),
    ("Home loan floating rates are linked to the repo rate and reset quarterly",
     "home_loan", 2025, "policy"),
    ("Home loan prepayment carries no penalty for floating rate borrowers",
     "home_loan", 2024, "faq"),
    ("Personal loans require a minimum credit score of 700 for salaried applicants",
     "personal_loan", 2025, "faq"),
    ("Personal loan interest rates range from 11 to 18 percent based on profile",
     "personal_loan", 2024, "policy"),
    ("Auto loans cover up to 90 percent of the vehicle's on-road price",
     "auto_loan", 2025, "faq"),
    ("Auto loan tenure can extend to seven years for new vehicles",
     "auto_loan", 2024, "policy"),
    ("Fixed deposits above five crore require branch manager approval",
     "fixed_deposit", 2025, "policy"),
    ("Premature fixed deposit withdrawal attracts a one percent penalty",
     "fixed_deposit", 2024, "faq"),
    ("Credit card annual fees are waived on yearly spends above two lakh",
     "credit_card", 2025, "faq"),
]

# One query, asked three ways — watch the result set narrow.
QUERY = "what documents and income proof do I need for a loan"


# =============================================================================
# HELPERS
# =============================================================================


def print_results(title: str, results: dict) -> None:
    """Chroma returns parallel lists: documents, metadatas, distances."""
    print(f"\n--- {title} ---")
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]
    if not docs:
        print("  (no results — the filter excluded everything)")
    for doc, meta, dist in zip(docs, metas, dists):
        # NOTE: Chroma returns DISTANCE (lower = more similar),
        # the inverse convention of the similarity scores in prototype 01.
        print(f"  [{meta['product']}/{meta['year']}/{meta['doc_type']}] "
              f"dist={dist:.3f}  {doc}")


# =============================================================================
# MAIN
# =============================================================================


def main() -> None:
    # PersistentClient writes to disk. (chromadb.Client() would be RAM-only —
    # that's the FAISS-like mode.)
    client = chromadb.PersistentClient(path=PERSIST_DIR)

    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        # ---- THE PERSISTENCE PROOF ----
        # On the second run we arrive here: the data outlived the process.
        # This is what FAISS alone doesn't give you.
        collection = client.get_collection(COLLECTION_NAME)
        print(f"PERSISTENCE PROVEN: found existing collection "
              f"'{COLLECTION_NAME}' with {collection.count()} docs on disk "
              f"(nothing re-embedded).")
    else:
        collection = client.create_collection(
            name=COLLECTION_NAME,
            # cosine distance to match prototypes 01/02 (default is L2)
            metadata={"hnsw:space": "cosine"},
        )
        print(f"Created collection '{COLLECTION_NAME}', embedding "
              f"{len(DOCUMENTS)} docs (first run only)...")
        collection.add(
            ids=[f"doc_{i}" for i in range(len(DOCUMENTS))],
            documents=[d[0] for d in DOCUMENTS],
            # Metadata: plain dicts. This is the queryable structure layer.
            metadatas=[{"product": d[1], "year": d[2], "doc_type": d[3]}
                       for d in DOCUMENTS],
        )

    # --- Query 1: pure semantic — searches ALL products ----------------------
    print_results(
        "1) Pure semantic search (whole collection)",
        collection.query(query_texts=[QUERY], n_results=TOP_K),
    )

    # --- Query 2: semantic + single metadata filter --------------------------
    # The filter is applied so only home_loan docs compete on similarity.
    print_results(
        "2) Same query, where product == home_loan",
        collection.query(query_texts=[QUERY], n_results=TOP_K,
                         where={"product": "home_loan"}),
    )

    # --- Query 3: semantic + compound filter (AND of two conditions) ---------
    # Mongo-style operators: $and, $or, $eq, $gt, $gte, $in ...
    print_results(
        "3) Same query, where product == home_loan AND year >= 2025",
        collection.query(query_texts=[QUERY], n_results=TOP_K,
                         where={"$and": [{"product": {"$eq": "home_loan"}},
                                         {"year": {"$gte": 2025}}]}),
    )

    print(
        "\nTAKEAWAY: same query, three different scopes. In a real bank RAG,\n"
        "filters carry access control ('only this user's product docs'),\n"
        "freshness ('only current policy year'), and routing - the semantic\n"
        "part is only half the retrieval story.\n"
        "Run me again to see persistence kick in."
    )


if __name__ == "__main__":
    main()

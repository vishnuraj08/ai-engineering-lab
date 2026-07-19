"""
=============================================================================
compare_context.py — THE HALLUCINATION DEMO (prototype-04 extension)
=============================================================================
THE ONE IDEA THIS FILE TEACHES:
    The single most convincing argument for RAG is watching the SAME model
    answer the SAME question twice:

        WITHOUT retrieval → it cannot know your documents, so it either
                            guesses confidently (hallucination) or refuses.
        WITH retrieval    → it answers from your document, with sources.

    The questions below are about the FICTIONAL Vishwas Bank policy PDF
    (documents/bank_loan_policy.pdf) — facts with odd, specific numbers
    that no model could have memorized from training data. Perfect bait.

PREREQUISITES:
    1. Ollama running with llama3.2 pulled
    2. python documents/make_sample_pdf.py     (creates the policy PDF)
    3. python main.py --index                  (indexes documents/)

RUN IT:
    python compare_context.py
=============================================================================
"""

import requests

from config import LLM_MODEL, OLLAMA_BASE_URL
from pipeline import RAGPipeline

# =============================================================================
# CONFIG
# =============================================================================

# Questions whose true answers exist ONLY in bank_loan_policy.pdf.
# (FOIR cap = 57%, spread above 770 CIBIL = 2.35%, processing fee cap = Rs. 11,800)
QUESTIONS = [
    "What is the maximum FOIR allowed for a home loan at Vishwas Bank?",
    "What spread over the repo rate does Vishwas Bank charge for a CIBIL score above 770?",
    "What is the processing fee cap for Vishwas Bank home loans?",
]

# Max tokens for the no-context answer (keep it short; we just want the claim).
NO_CONTEXT_MAX_TOKENS = 150


# =============================================================================
# THE "WITHOUT RAG" SIDE — a raw LLM call, no retrieval, no system prompt
# =============================================================================


def ask_without_context(question: str) -> str:
    """Call Ollama's native REST API directly with ONLY the question.

    Note we deliberately use the plain /api/generate endpoint here (not the
    pipeline, not a framework) so it's obvious nothing is being added — this
    is the model alone, answering from whatever its training data contained.
    """
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": question,
            "stream": False,  # one JSON reply instead of a token stream
            "options": {"num_predict": NO_CONTEXT_MAX_TOKENS},
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


# =============================================================================
# MAIN — side-by-side comparison
# =============================================================================


def main() -> None:
    pipeline = RAGPipeline()  # loads the saved index built by `main.py --index`

    for question in QUESTIONS:
        print("\n" + "=" * 74)
        print(f"QUESTION: {question}")

        # --- Without retrieval ---------------------------------------------
        print("\n[WITHOUT RAG] raw model, no documents:")
        print(f"  {ask_without_context(question)}")

        # --- With retrieval --------------------------------------------------
        result = pipeline.query(question)
        print("\n[WITH RAG] same model + retrieved policy chunks:")
        print(f"  {result['answer'].strip()}")
        for src in result["sources"]:
            print(f"    source: {src['source_file']}  "
                  f"(similarity {src['similarity_score']})")

    print(
        "\nWHAT TO LOOK FOR: without RAG the model invents plausible numbers\n"
        "or admits ignorance - it has never seen Vishwas Bank's policy. With\n"
        "RAG it states the document's figures AND cites the source file.\n"
        "Also watch for naive-RAG FAILURES (blended numbers, chunk-boundary\n"
        "truncation) - they motivate hybrid search (05) and reranking (06)."
    )


if __name__ == "__main__":
    main()

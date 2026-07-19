# AI Engineering Lab

**One concept per folder. Runnable in minutes. Explained like a teacher, measured
like an engineer.**

A hands-on lab of standalone prototypes covering the modern AI engineering stack —
embeddings, vector search, RAG, hybrid retrieval, reranking, LangChain/LangGraph
agents, evaluation, model serving, fine-tuning, MLOps, and AI safety. Built by a
banking-technology engineer, so every example is banking-flavored: loan products,
policy circulars, credit risk, financial news.

**What makes this different from tutorial repos:**

- 🧩 **Standalone & parameterized** — copy any folder out and it still runs; every
  tunable lives in a commented `CONFIG` block, so learning = change a knob, re-run,
  observe.
- 📏 **Measured, not claimed** — READMEs contain real numbers from real runs on
  modest hardware (speed/recall tables, score separations, latency economics).
- 🔍 **Honest about failures** — where naive RAG blends facts or a fusion algorithm
  demotes the right answer, that's documented and explained, because the failure
  modes *are* the curriculum.
- 🐛 **[LESSONS.md](LESSONS.md)** — every real bug hit while building this, written
  as symptom → investigation → root cause → fix → general principle.

Use it to **learn** (follow the numbered order), to **reference** (each concept's
interview questions are answered where it's implemented), or to **teach** (each
folder is a self-contained lesson with a live demo).

*Workflow note: built in an AI pair-programming setup (Claude Code) — every
prototype is then run, tested, tweaked, and studied hands-on, per the working
method in [PLAN.md](PLAN.md). The debugging stories in [LESSONS.md](LESSONS.md)
are from real sessions.*

> 📋 **[PLAN.md](PLAN.md) is the master document** — full plan, environment setup, and
> step-by-step execution guide for every prototype. Start there.
> 🔧 **[LESSONS.md](LESSONS.md)** — every real bug hit while building this lab, with
> the full debugging thought process and the general principle extracted from each.

## Learning map

### Batch 1 — Retrieval fundamentals
| # | Prototype | What you learn |
|---|-----------|----------------|
| [01](01-embeddings/) | Embeddings playground | Embeddings, cosine similarity, semantic vs keyword matching |
| [02](02-vector-search-faiss/) | Vector search with FAISS | Flat vs IVF vs HNSW, speed/recall trade-offs, dense-retrieval lineage (DPR/RetriBERT → modern encoders) |
| [03](03-chromadb/) | ChromaDB + metadata filtering | Persistent vector DBs, filtering, when FAISS isn't enough |
| [04](04-naive-rag/) | Naive RAG, fully local | PDF loading, chunking, grounded generation with Ollama, Modelfile, hallucination demo |

### Batch 2 — Retrieval quality
| # | Prototype | What you learn |
|---|-----------|----------------|
| [05](05-hybrid-search/) | Hybrid search | BM25 + vectors, reciprocal rank fusion |
| [06](06-reranking/) | Reranking | Cross-encoders vs bi-encoders, BGE reranker, FlashRank |

### Batch 3 — Orchestration & agents
| # | Prototype | What you learn |
|---|-----------|----------------|
| 07 | LangChain LCEL | Chains, runnables, memory, advanced retrievers, provider swaps (Groq/Gemini) |
| 08 | LangGraph basics | StateGraph, conditional edges, router pattern |
| 09 | LangGraph multi-agent | Supervisor, checkpointer, human-in-the-loop, reflection, LangSmith tracing |
| 10 | Structured output & tool calling | Function calling, Pydantic schemas, a hand-rolled ReAct loop |

### Batch 4 — Quality & serving
| # | Prototype | What you learn |
|---|-----------|----------------|
| 11 | RAG evaluation | RAGAS metrics proving pipeline improvements with numbers |
| 12 | FastAPI serving | Async endpoints, streaming, pydantic-settings, pytest, CI |

### Batch 5 — ML engineering
| # | Prototype | What you learn |
|---|-----------|----------------|
| 13 | Classical ML + MLflow + DVC | Credit-risk model, experiment tracking, data versioning |
| 14 | FinBERT — domain encoders | HF pipelines, domain fine-tuned models, encoder-vs-LLM decisions |
| 15 | Fine-tuning with LoRA | PEFT + TRL on Kaggle GPU, before/after comparison |
| 16 | Dockerize the RAG API | Dockerfile, Compose, Prometheus + Grafana monitoring |
| 17 | PostgreSQL + pgvector | SQL + vector search in one query, SQLAlchemy, HNSW indexes |
| 18 | AI safety | PII detection (Indian banking entities), prompt-injection attack & defense |

Post-core extensions (MCP server, LlamaIndex, Redis caching, GraphRAG): see
[PLAN.md — Part D](PLAN.md#part-d--post-core-extensions).

## Running the prototypes

One virtualenv for the whole lab (see [PLAN.md — Part B](PLAN.md#part-b--one-time-setup-phase-0)):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
cd 01-embeddings
pip install -r requirements.txt
python main.py
```

Prototype 04 onward needs [Ollama](https://ollama.com) with a small local model:

```bash
ollama pull llama3.2
```

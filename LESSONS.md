# LESSONS.md — Every Fix, With the Thought Process

> Companion to [PLAN.md](PLAN.md). The prototypes teach concepts; this file teaches
> **debugging judgment** — each entry is a real problem hit while building this lab,
> written as: *Symptom → Investigation → Root cause → Fix → The general principle.*
> These stories are interview gold precisely because they're specific and true.
> Newest lessons get appended at the bottom as the lab grows.

---

## 1. The broken base environment (why the lab has its own venv)

- **Symptom:** `from sentence_transformers import SentenceTransformer` crashed in the
  base Anaconda env: `ImportError: cannot import name 'cached_download' from
  'huggingface_hub'`.
- **Investigation:** the base env had `sentence-transformers 2.2.2` (from ~2023) next
  to a much newer `huggingface_hub`. ST 2.2.2 calls `cached_download`, which
  huggingface_hub deleted in later versions.
- **Root cause:** *dependency drift* — two packages that were compatible when
  installed, upgraded independently until they weren't. Classic shared-environment rot.
- **Fix:** a dedicated `.venv` for the lab with fresh, mutually-consistent versions.
  The base Anaconda env was left completely untouched — the IDBI project may depend
  on its exact old versions.
- **Principle:** *never share one Python environment across unrelated projects.* An
  environment is part of a project's state. Also: an ImportError deep inside a
  library's internals almost always means "version mismatch", not "your code is wrong".

## 2. FAISS demo returned the same sentence five times (duplicate corpus)

- **Symptom:** prototype 02's top-5 results were five copies of one sentence, and
  HNSW's recall@5 read a suspicious 0.50.
- **Investigation:** the synthetic corpus came from 7 templates × 8 products × 10
  cities = 560 unique sentences — but we generated 5,000. Thousands of exact
  duplicates → *identical vectors*.
- **Root cause:** with duplicate vectors, "which copy is the true top-5" is arbitrary,
  so comparing an approximate index's IDs against the exact index's IDs measures
  coin-flips, not recall. The metric itself was corrupted by the data.
- **Fix:** append random amount/tenure details so every sentence is unique. Recall
  went to a truthful 1.00 and the top-5 became five *different* relevant docs.
- **Principle:** *dedupe before indexing* (real corpora are full of near-duplicates —
  same circular re-issued, same FAQ pasted twice), and *when a metric looks weird,
  suspect the data before the algorithm.*

## 3. The PDF generator crashed on an em-dash (encoding, part 1)

- **Symptom:** `fpdf2` raised `FPDFUnicodeEncodingException` writing the title
  "Retail Loan Policy 2026 — Vishwas Bank".
- **Root cause:** fpdf2's built-in Helvetica supports only latin-1; the em-dash (—,
  U+2014) is outside it.
- **Fix:** use "-" in the PDF text (or embed a Unicode TTF font — heavier, correct
  for production).
- **Principle:** document pipelines have *encoding boundaries at both ends* —
  generation (fonts) and extraction (see pdfplumber returning `None` for image-only
  pages, guarded in `loader.py`). Rupee signs, Hindi text, smart quotes: all will
  find these edges in real banking documents.

## 4. A print() crashed the reranker (encoding, part 2)

- **Symptom:** prototype 06 exited with `UnicodeEncodeError: 'charmap' codec can't
  encode character '→'` — after all the ML work had already succeeded.
- **Investigation:** the traceback pointed at a `print()` line containing "→".
- **Root cause:** Windows terminals default to cp1252, which has no "→". The *fancy
  arrow in a status message* killed the run, not the model.
- **Fix:** ASCII-only console output ("->"). Unicode stays fine inside files
  (READMEs, code comments) — it's the *console* that's cp1252.
- **Principle:** *know which encoding each output channel uses.* Also a debugging
  habit: read the last frame of the traceback first — the crash was in `print`,
  which instantly ruled out FAISS/torch/the model.

## 5. The RAG bot answered wrong even WITH retrieval (naive RAG's real failure modes)

- **Symptom:** in prototype 04's hallucination demo, one answer blended the FOIR cap
  (57%) with LTV numbers (82%/73%) from a neighboring sentence; another question
  failed entirely, retrieving a fragment starting `"ns up to Rs. 35 lakh"`.
- **Investigation:** looked at the retrieved chunks themselves (always inspect the
  context, not just the answer): the 500-char fixed-size chunker had split section 5
  mid-sentence, and top-3 retrieval pulled a chunk where two different rules sat
  side by side.
- **Root cause:** (a) chunk boundaries that ignore document structure destroy
  meaning at the edges; (b) an LLM given loosely-relevant context will confidently
  weave adjacent numbers together — *retrieval imprecision becomes generation error*.
- **Fix (deliberate):** not fixed in 04 — documented in its README as observed
  results. These failures are the *motivation* for hybrid search (05), reranking
  (06), and evaluation (11). First experiment: change `CHUNK_SIZE` and re-run.
- **Principle:** *naive RAG's failures are systematic, not random* — name them
  (boundary truncation, context blending) and you know which upgrade fixes which.
  And: demos that only show successes teach nothing.

## 6. Hybrid search demoted the right answer (RRF done wrong)

- **Symptom:** prototype 05's fused ranking put the doorstep-banking doc — the one
  correct answer, and vector search's #1 — at position 4, below junk.
- **Investigation:** printed all three rankings side by side. BM25 had scored every
  doc 0 (no token overlap) yet still produced a "ranking" — `argsort` of all-zeros
  is arbitrary order. Those arbitrary ranks earned RRF votes. A doc that was
  mediocre-but-present in both lists beat one that was #1 in one list and noise in
  the other.
- **Root cause:** fusing *full rankings* instead of *candidate lists*. A rank must
  be earned by a nonzero score; ranking non-matches gives noise a vote.
- **Fix:** each system contributes only its top-N candidates with score > 0
  (`CANDIDATES_PER_SYSTEM`) — which is exactly why production engines fuse top-100
  candidate lists, a detail that never made sense from blog posts alone.
- **Principle:** *absence of evidence is not a ranking.* When a fusion/ensemble
  misbehaves, print each component's raw output — the bug is usually in what one
  component claims to know.

## 7. …and then it still leaked junk (tokenization IS lexical search)

- **Symptom:** after fix #6, BM25 *still* offered irrelevant candidates for
  "can bank staff come to my house because I am elderly".
- **Investigation:** printed the token overlaps: matches were "to" and "can" —
  stopwords. With only 10 docs, even stopwords carry nonzero BM25 weight.
- **Root cause:** naive `.lower().split()` tokenization. BM25 is only as good as
  its tokens.
- **Fix:** punctuation stripping + a stopword list (see `tokenize()` in 05). Bonus
  discovery: splitting punctuation turned "bank's" into "bank", giving BM25 a
  *legitimate* weak match on the right doc.
- **Principle:** *lexical search quality = tokenization quality* — this is why real
  engines (Elastic/OpenSearch) have analyzers, stemmers, and stopword filters. When
  BM25 surprises you, print the tokens.

## 8. The test suite had never actually passed (mock at the seam you own)

- **Symptom:** running 04's inherited pytest suite: 9 failures + 9 errors, all
  `AttributeError: module 'components.generator' does not have the attribute
  'Anthropic'`.
- **Investigation:** the tests did `patch("components.generator.Anthropic")` — valid
  only when generator.py had `from anthropic import Anthropic` at module level. The
  multi-provider refactor moved the import inside `_init_anthropic()`. The suite
  was written before that refactor and (per the project's own notes) never run.
- **Root cause:** two compounding issues. (a) *Patching a module's import binding
  couples tests to import style* — a pure refactor broke every test without changing
  behavior. (b) *An unexecuted test suite is documentation, not tests.*
- **Fix:** mock at the stable seam the code actually calls — the instance attribute
  `generator.client` — and force the offline-safe provider path with
  `patch("components.generator.LLM_PROVIDER", "ollama")` so tests don't depend on
  config defaults. All 71 tests pass; an ollama-connection-error test was added.
- **Principle:** *mock objects you own (attributes, interfaces), not other people's
  import paths* — and run tests the moment they're written; a red-green cycle is the
  only proof a test tests anything.

## 9. The embedding model got bank products wrong (model choice is measurable)

- **Symptom:** in prototype 01, MiniLM ranked Personal Loan above Fixed Deposit for
  "where can I keep my savings safely and earn interest" — plainly wrong — and
  scored the wedding-funds query as a 0.213 vs 0.212 coin flip.
- **Investigation:** re-ran the identical texts through `BAAI/bge-small-en-v1.5`:
  savings query fixed (FD first, 0.685), and the right answers got *confident*
  margins (0.70 vs 0.44). But the wedding query stayed a coin flip (0.581 vs 0.580)
  in both models.
- **Root cause(s):** MiniLM is a small general model — retrieval-tuned BGE is simply
  better; but "urgent funds for a wedding" ties because the query genuinely shares
  surface meaning with several money concepts — a *ceiling of bi-encoder retrieval
  itself*, not of any particular model.
- **Fix/response:** documented both models' numbers in 01's README; the ceiling is
  what rerankers (06) and hybrid signals (05) exist to break.
- **Principle:** *swap the model and measure — embedding choice is an experiment,
  not a belief.* And when two candidates tie at 3 decimal places, no better
  bi-encoder will save you; you need a different mechanism.

---

*Add new entries below as the lab grows — one entry per real debugging session,
always with the principle extracted.*

# 04-naive-rag — context for Claude sessions

This folder is **prototype 04 of the ai-engineering-lab** — an adopted copy of the
standalone `rag_prototype` project (original lives at
`C:\Users\vishnuraj\Documents\Projects\rag_prototype`, pushed to
github.com/vishnuraj08/rag-prototype). The lab's master plan is `../PLAN.md`
(see "04 — Naive RAG, fully local").

Lab-specific extensions added on top of the original:
- PDF loading via pdfplumber (`components/loader.py → _load_pdf_file`)
- `documents/make_sample_pdf.py` — generates the fictional Vishwas Bank policy PDF
- `compare_context.py` — hallucination demo (same question with vs without RAG)
- `Modelfile` — custom `bank-assist` Ollama model
- `config.py`: default provider is `ollama` / `llama3.2`

Conventions (from PLAN.md): standalone folder, all tunables in `config.py`,
heavy teaching comments, runnable via `python main.py --index --interactive`.
Tests: `pytest tests/ -v -m "not slow"`.

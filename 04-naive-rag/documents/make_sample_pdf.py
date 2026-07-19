"""
=============================================================================
make_sample_pdf.py — generate the demo banking-policy PDF
=============================================================================
HELPER SCRIPT, not part of the RAG pipeline. It writes a small fictional
"retail loan policy" PDF into this documents/ folder so the loader's PDF
path (components/loader.py → _load_pdf_file) has something real to chew on.

The content is FICTIONAL but realistic — specific numbers on purpose, because
the hallucination demo (compare_context.py) needs facts the base LLM cannot
possibly know from training data.

RUN (once):
    pip install fpdf2
    python documents/make_sample_pdf.py

Swap idea: replace this file's output with a real public RBI circular PDF
downloaded from rbi.org.in → same pipeline, real document.
=============================================================================
"""

from pathlib import Path

from fpdf import FPDF

OUTPUT_PATH = Path(__file__).parent / "bank_loan_policy.pdf"

# Fictional policy text. The ODD, SPECIFIC numbers are deliberate — if the
# model answers these correctly WITHOUT retrieval, it guessed; if it answers
# correctly WITH retrieval, RAG worked and we can prove where the answer
# came from.
SECTIONS = [
    # NOTE: stick to latin-1 characters here — fpdf2's built-in Helvetica
    # cannot encode unicode like em-dashes; it raises FPDFUnicodeEncodingException.
    # (Real-world lesson: PDF generation and PDF extraction both have encoding edges.)
    ("Retail Loan Policy 2026 - Vishwas Bank (Fictional)",
     "This document defines the retail lending policy of Vishwas Bank, a "
     "fictional bank used for a RAG learning prototype. Version 3.2, "
     "effective 1 April 2026."),
    ("1. Home Loan Eligibility",
     "Applicants must be aged 23 to 62 years at loan maturity. Minimum net "
     "monthly income is Rs. 43,500 for salaried applicants and Rs. 61,000 "
     "for self-employed applicants. The maximum loan-to-value ratio is 82 "
     "percent for loans up to Rs. 35 lakh and 73 percent above that. The "
     "Fixed Obligation to Income Ratio (FOIR) including the proposed EMI "
     "must not exceed 57 percent."),
    ("2. Interest Rates",
     "Home loan floating rates are benchmarked to the repo rate plus a "
     "spread of 2.35 percent for CIBIL scores above 770, and 2.95 percent "
     "for scores between 700 and 770. Applications below a 700 score are "
     "referred to the credit committee."),
    ("3. Required Documents",
     "Salaried applicants: salary slips for the last 4 months, Form 16 for "
     "2 years, bank statements for 8 months, PAN, and one address proof. "
     "Self-employed applicants: ITR with computation for 3 years, GST "
     "returns for 12 months, and current account statements for 12 months."),
    ("4. Prepayment and Foreclosure",
     "Floating-rate home loans carry zero prepayment penalty. Fixed-rate "
     "loans attract a foreclosure charge of 2.15 percent on the outstanding "
     "principal if closed within 42 months of disbursal."),
    ("5. Processing Fee",
     "The processing fee is 0.45 percent of the sanctioned amount, capped "
     "at Rs. 11,800 inclusive of taxes, and is non-refundable after the "
     "sanction letter is issued."),
]


def main() -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    for title, body in SECTIONS:
        pdf.set_font("Helvetica", style="B", size=13)
        # multi_cell wraps long text automatically; w=0 = full page width
        pdf.multi_cell(w=0, h=8, text=title)
        pdf.ln(1)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(w=0, h=6, text=body)
        pdf.ln(4)

    pdf.output(str(OUTPUT_PATH))
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

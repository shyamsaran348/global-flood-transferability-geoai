# Geographies (MDPI) submission checklist

Build: `python paper/manuscript/build.py` → `build/manuscript.docx`, `build/supplementary.docx` (+ .md).
Edit only `manuscript_src.md` and `references.py`. Citations are `[@key]`, numbered automatically in order of first
appearance; figures come from `scripts/make_paper_figures.py` (600 dpi PNG + PDF in `outputs/figures/paper/`).

## Journal rules applied (from mdpi.com/journal/geographies/instructions, read 2026-12-13)
- [x] Article type; no length limit; structure: Introduction, Materials and Methods, Results, Discussion, Conclusions
- [x] Abstract a single paragraph without headings, ≤ ~200 words (currently 186)
- [x] 3–10 keywords (9)
- [x] References numbered in order of first appearance, [1], [1–3], [1,3], before punctuation; full titles; DOIs included
- [x] Figures ≥ 600 dpi, RGB, numbered in order and placed near their first citation; table columns have headings
- [x] Software names and versions in Methods; code availability stated
- [x] Data Availability Statement (mandatory)
- [x] Conflicts of Interest
- [x] Generative-AI use declared in the Acknowledgments and the cover letter (moved out of Section 2.9 at the author's request, 2026-12-13)
- [x] Cover letter with the two required statements (`cover_letter.md`)

## Only you can do these
1. **Names and affiliations:** your surname, your supervisor's name, full address (city, postcode, state, country) and emails.
   Replace every `[...]` placeholder, then search for "AUTHOR TO CONFIRM".
2. **Author contributions (CRediT), funding and the AI declaration:** confirm or correct the drafted text.
3. **Move into the MDPI Word template:** https://mdpi-res.com/files/word-templates/geographies-template.dot.
   Copy each section into its matching template style. The figures are separate files you can insert.
4. **Suggested reviewers:** three people from other institutions, with no co-authorship in the last three years.
   Enter them in the submission system, not the letter.
5. **Repository:** make it public with a licence (e.g. MIT) before submission, so the Data Availability link works.
   Tag a release so the paper points to a fixed version.
6. **References:** check the author initials against the PDFs. Crossref gave only first initials for some entries.
   The reference list has 34 entries. MDPI sets no number, but similar *Geographies* articles usually have 40–60. Candidates to add from your
   reading are listed in `paper/literature_review.md` ("Still for you to do"), e.g. a UNDRR/CRED source and MODIS under-detection studies.
7. **Read it yourself and with ma'am:** check the claims, the framing and the English (MDPI says English is the
   authors' responsibility).
8. **APC:** CHF 1200 if accepted. Check whether your institution has an MDPI agreement (IOAP discount).

## Optional
- Graphical abstract (PNG/JPEG/TIFF, at least 560 × 1100 px). Figure 5 is a good basis.
- Post a preprint (MDPI allows it). Do not post the MDPI template itself.

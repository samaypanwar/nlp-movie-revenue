# Handoff prompt for a new local session

Paste everything below the line into a new Claude Code session opened in the unzipped `analysis_critique/` folder.

---

I'm finishing an assignment for 46-924 NLP in Finance (CMU, Prof. Yurko). The current folder holds my work so far. Read `README.md` first, then `v2_loughran_mcdonald/latex/main.tex`. That's the version I'm submitting; v1, v3 and v4 are alternatives I'm not using.

**Assignment (5 parts, graded on Gradescope, so each part must be easy to locate on the page):**
1. Link to a public NLP-in-finance analysis.
2. Describe it in 1–2 paragraphs: question of interest; data and whether it's public; NLP methodology; main conclusion.
3. Critique it in 1–2 paragraphs: are conclusions consistent with the NLP results; was the NLP used appropriately; what was done well; what was poor or incorrect (using course material); what I'd change.
4. Ask an AI/LLM to critique it: name the model, include the exact prompt, include the AI's critique.
5. Compare my critique with the AI's in 1–2 paragraphs: do we agree on the NLP use; what I had that it didn't; what it had that I didn't.

**Chosen paper:** Loughran & McDonald (2011), "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks," *Journal of Finance* 66(1):35–65. https://papers.ssrn.com/abstract=1331573

**Current state:**
- `v2_loughran_mcdonald/latex/main.tex` is IEEEtran in single-column layout (`conference,onecolumn`, 1in margins). Sections are numbered 1–5 to match the parts. It `\input`s `prompt.tex` (the Part 4 prompt) and `aicrit.tex` (the AI critique). Build it with `pdflatex main.tex`, run twice. Copy `main.pdf` to `../Analysis_Critique_IEEE.pdf` once it's final.
- Part 4's AI critique came from a fresh Claude Opus 5.5 session that never saw my critique. It must stay word for word: don't edit `aicrit.tex` or `prompt.tex`, except to fix LaTeX formatting.
- `critique.md` in the same folder is the older Markdown version of the same content and is no longer the source of truth.

**Style rules for anything you write or edit in Parts 2, 3 and 5:**
- Write in my voice. If the `samay-voice` skill is available, use it.
- Use simple, digestible sentences: one idea per sentence, and a mix of short and long ones.
- Use some semicolons, but not stacked clauses.
- No AI filler words (delve, crucial, robust, leverage, moreover, furthermore, notably, comprehensive, and so on).
- Keep the 1–2 paragraph limit per part.

**Things still to check, which I couldn't do in the cloud session (arXiv and SSRN were blocked, so nobody read the full paper):**
1. Get the paper PDF and verify every factual claim in Parts 2 and 3: the 1994–2008 sample, 2,337 negative words, the 73.8% misclassification share, the six lists, how the tf-idf weighting works, the filing-period return window, and the controls.
2. Verify the AI's claims I lean on in Part 5. The main one: once both lists are tf-idf weighted, the Harvard (H4N) list also becomes significant with a coefficient close to Fin-Neg's. Also check that idf is computed over the full sample, and that the MD&A-only results are weaker. If a claim is wrong, adjust Part 5 to say the AI got it wrong; that's a useful comparison point in its own right.
3. Check the bibliography entries for Lazy Prices (J. Finance 75(3), 2020, pp. 1371–1415) and Jegadeesh & Wu (J. Financial Economics 110(3), 2013, pp. 712–729).
4. Confirm the author block (name / Andrew ID / program) is what the course wants.

Start by building the PDF and showing me any issues, then work through the checks with me.

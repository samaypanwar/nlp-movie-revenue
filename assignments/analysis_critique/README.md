# 46-924 Analysis Critique — versions

Each folder is a complete submission (Parts 1–5) on a different paper. `critique.md` is the source; `Analysis_Critique.pdf` is the Gradescope-ready render (Parts 4 and 5 each start on a new page). Rebuild with `./build.sh <folder>`.

| Folder | Paper | NLP method | Data public? |
|---|---|---|---|
| `v1_lopez_lira_tang` | Lopez-Lira & Tang — *Can ChatGPT Forecast Stock Price Movements?* (arXiv 2304.07619) | Zero-shot LLM prompting | No (RavenPack, CRSP) |
| `v2_loughran_mcdonald` | Loughran & McDonald (2011) — *When Is a Liability Not a Liability?* (JF) | Sentiment dictionaries, tf-idf weighting | 10-Ks yes; returns no |
| `v3_ke_kelly_xiu` | Ke, Kelly & Xiu (2019) — *Predicting Returns with Text Data* (NBER w26186) | Supervised screening + topic model (SESTM) | No (Dow Jones, CRSP) |
| `v4_finbert_araci` | Araci (2019) — *FinBERT* (arXiv 1908.10063) | BERT further pre-training + fine-tuning | Yes (PhraseBank, FiQA) |

The AI critique in each was produced by a fresh Claude session given only the prompt shown in Part 4.

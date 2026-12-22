# Retrieval evaluation set

`retrieval_questions.json` is a hand-labelled set used by
`scripts/evaluate_retrieval.py` to measure whether retrieval finds the page
that actually contains the answer.

## Writing questions

Aim for 15–20 questions, spread across all four documents:

| Document | Pages |
|---|---|
| `CBE ANNUAL REPORT 2023-24.pdf` | 161 |
| `fta_performance_survey_final_report_2022.pdf` | 155 |
| `Audit Report - 2023.pdf` | 95 |
| `tax_expenditure_ethiopia_2021_22.pdf` | 60 |

1. Open the PDF, find a fact, and write the question **in your own words**,
   the way a user would ask it. Avoid copying the sentence from the page;
   that makes retrieval look better than it is.
2. Record every page where the answer appears in `expected_pages`
   (1-indexed, as printed by the PDF viewer).
3. Mix the `type`: plain facts, numbers inside tables, and broader
   "what does the report say about…" questions.
4. Check the page was extracted (scanned pages may have little text):

   ```bash
   PYTHONPATH=src python scripts/evaluate_retrieval.py --show-page "CBE ANNUAL REPORT 2023-24.pdf" 73
   ```

Write the questions **before** looking at retrieval results, and don't edit
them afterwards to make a method look better.

## Running

```bash
PYTHONPATH=src python scripts/evaluate_retrieval.py --k 5
```

Results are printed and saved to `.refinery/eval/retrieval_results.json`.

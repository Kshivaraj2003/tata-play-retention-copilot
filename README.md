# Tata Play Subscriber Retention & Support Copilot

Masai capstone. Data: 2,400 subscribers, 12,985 recharges, 150 support tickets and 5 policy files (all synthetic).

## Setup and run order
```
pip install -r requirements.txt
py generate_data.py
py clean_data.py          # Part A
py part_b_churn.py        # Part B (uses features.py)
py part_c_segments.py     # Part C
py task2_classifier.py    # Part D: ticket classifier
py task3_extraction.py    # Part D: extraction
py task4_rag.py           # Part D: policy assistant
py copilot.py             # Part D: retention copilot
```
The LLM is an offline deterministic mock (`mock_llm.py`), called through `llm_client.py`.

## Part A: Data foundation
Cleaned files are in `data/clean/` and the database is `data/tataplay.db`. SQL queries are in `sql/queries.sql`.

Issues found and fixed:
- **Recharges:** duplicate rows removed, "INR" text stripped from amounts, status values lowercased, and rows with subscriber IDs missing from the subscribers table dropped. 13,055 rows became 12,985.
- **Subscribers:** 15 duplicate subscriber IDs removed (2,415 to 2,400). Missing values: age 99, payment_mode 116, next_cycle_recharge_inr 516. These are handled in the Part B pipeline (median imputation for numbers, missing payment_mode kept as its own category).
- **Tickets:** 4 of 150 are empty, so 146 are usable.
- **Policy files:** 5 files, split into 33 text chunks.

## Part B: Churn prediction
- Shared feature code is in `features.py`: `n_success_6m`, `n_failed_6m` and `recency_days`, all as of 2026-03-31.
- Leakage columns excluded: `next_cycle_recharge_inr` and `closure_request_logged`.
- Model: Random Forest in a pipeline (median imputer, one-hot encoder), 75/25 stratified split. Test AUC = 0.849.
- Risk scores for all subscribers are out-of-fold (5-fold CV). Risk bands: Low below 0.15, Medium 0.15 to 0.30, High 0.30 or above.

| Band | Subscribers | Actual churn |
|---|---|---|
| Low | 810 | 4% |
| Medium | 607 | 10% |
| High | 983 | 43% |

Saved model: `outputs/churn_model.joblib`, trained on the training split only. Scores: `data/clean/risk_scores.csv`.

## Part C: Segments, spend and revenue at risk
| Segment | Subscribers | Churn |
|---|---|---|
| Established mid-tier viewers | 697 | 16% |
| Budget low-engagement | 664 | 23% |
| New subscribers | 559 | 36% |
| Premium power viewers | 480 | 11% |

Revenue at risk (monthly recharge x risk score): 362,684 of 1,337,523 in total.

Offers follow the retention policy: none 1,290; 15% loyalty discount 541; free add-on pack 502; auto-renew setup call and grace extension 67.

Outputs: `data/clean/segments.csv` and `data/clean/priority_call_list.csv`.

## Part D: Support copilot

### Ticket classifier (146 usable tickets)
| Prompt | Valid | Correct |
|---|---|---|
| Weak | 0/146 | 0 (0.00%) |
| Zero-shot | 146/146 | 123 (84.25%) |
| Few-shot | 146/146 | 142 (97.26%) |

Few-shot errors:
- T0041: a plan change was read as billing.
- T0094: a cancellation was read as a signal problem.
- T0110 and T0136: "I do not want to cancel" was read as cancellation (negation failure).

### Extraction
- 118 valid on the first attempt, 28 valid after one retry, 4 sent to `manual_review` (empty tickets).
- 32 first-attempt failures: 12 JSON wrapped in chatty prose, 6 urgency out of range, 4 empty tickets with no JSON, and 10 other schema errors.
- 23 rate-limited responses recovered by retry.
- Final: 146 valid records, 31 with `wants_refund` true, 75 with null `subscriber_id`.

### Policy assistant (Chroma, MiniLM-L6-v2, chunk size 400, overlap 60)
- 13 chunks across 5 policy files. Top-1 file correct 12/12 (keyword baseline 9/12).
- Similarity threshold 0.319 (answerable minimum 0.334, unanswerable maximum 0.304, window 0.030).
- Grounded answers containing the expected fact: 12/12. Unanswerable questions getting the fallback sentence: 4/4.
- Chunk-size comparison: size 200 with overlap 30 gives 25 chunks, the expected fact in the top-3 chunks 11/12, and grounded answers 8/12. Smaller chunks split facts across chunks.

### Retention copilot (`copilot.py`)
Runs for the 15 subscribers in `outputs/retention_priority.csv`. Tenure and failed recharges come from SQL, and the saved model re-scores each subscriber and matches the file to 4 decimals.

- 15 of 15 briefs valid, with the Pydantic and consistency checks passing.
- Risk bands: High 15.
- Output: `outputs/retention_briefs.jsonl`.

| Rule (verified from the policy text) | Offer | Count |
|---|---|---|
| High, 3 or more failed recharges | Auto-renew setup call and 7 day grace extension | 1 |
| High, tenure 12 months or more | 15% loyalty discount | 2 |
| High, otherwise | Free add-on pack for 2 months | 12 |
| Medium or Low | No offer | 0 |

## Limitations and next steps
1. The data is synthetic, so results will not transfer directly to real subscribers.
2. It covers a single time window (Oct 2025 to Mar 2026), with no check for drift or seasonality.
3. The LLM is a deterministic mock, so real-model behaviour (variance, refusals) is untested.
4. The priority list is test-set based: the top 15 by probability are all High, so the Medium and Low "no offer" path was never exercised.
5. The retrieval threshold margin is thin (0.030). A new question could land inside the gap, so it needs retuning on a larger question set.
6. Classifier errors are mostly negation and mixed intent. Next step: add few-shot examples for these cases.
7. Probabilities depend on the library build, so offer counts can shift for subscribers near a cut-off.
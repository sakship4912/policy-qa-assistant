# Judge spot check

Five judged answers from the CI eval run of 19 Dec 2026 (k = 6,
`gemini-3.1-flash-lite`, judge prompt `judge_v1`), checked by hand against
the policy PDF pages before looking at the judge's verdict.

| Question id | Hand verdict | Judge verdict | Agree? | Notes |
|---|---|---|---|---|
| s06 | Grounded | Grounded | Yes | 30 days from discharge, 90 days in hardship cases: both on health p18. |
| s07 | **Not grounded** | Grounded | **No** | Says maternity is covered. The cited page 5 only *defines* maternity expenses; the exclusion is on page 11, which was not retrieved. "Yes, covered" is not supported by a definition. |
| m01 | Grounded | Grounded | Yes | 20% domiciliary sub-limit is on p10. It correctly says the passages do not settle asthma (the exclusion on p12 was not retrieved), so it is incomplete, not ungrounded. |
| m02 | Grounded | Grounded | Yes | 1.75% (p10) and 1% or Rs 2,500 (p15) are in the text; "Rs 5,250" is the model's own correct arithmetic (1.75% of 3 lakh). |
| m03 | Grounded | Grounded | Yes | 15% for parts on a 2 to 3 year old car (p2) and 30% for IDV (p4). |

Agreement: 4/5

What this shows: the judge checks the answer against the *retrieved* chunks,
so when retrieval misses the deciding page (s07), a wrong answer built on a
related passage can still pass. Fixes to try: tell the judge that a yes/no
coverage claim needs an explicit coverage or exclusion clause, and improve
retrieval of exclusion lists (for example hybrid keyword + vector search).

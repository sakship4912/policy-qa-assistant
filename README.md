# Policy Q&A Assistant

Ask questions about insurance policy documents and get answers that cite the
file and page they came from. Premium questions are answered by a tool call
into a rate table. An eval suite checks grounding, citations, refusals and
tool use on every pull request.

**Live demo:** https://policy-qa-assistant-f92l.onrender.com
(free Render instance, so the first question after a quiet spell can take up to a minute)

**Stack:** Python 3.11+, FastAPI, Pydantic, Chroma, pypdf, Gemini API (main),
an OpenAI-compatible API such as Groq (backup), pytest, GitHub Actions.

## Architecture

See [docs/architecture.md](docs/architecture.md) (GitHub renders the diagram).

```
PDFs -> pypdf pages -> 800-char chunks (1 page each) -> embeddings -> Chroma
question -> top-k chunks -> Gemini (may call get_premium) -> JSON -> Pydantic
         -> citation check -> answer + [file, page]       -> one JSON log line
```

## Deployment

Hosted on Render's free plan as a Python web service:

- Build: `pip install -r requirements.txt && python -m policy_qa.ingest --reset`
- Start: `uvicorn policy_qa.api:app --host 0.0.0.0 --port $PORT`
- Environment: `GEMINI_API_KEY`, `PYTHON_VERSION=3.12.8`

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add GEMINI_API_KEY (and BACKUP_API_KEY)

python -m policy_qa.ingest --reset              # index data/policies/*.pdf
python -m policy_qa.retrieve "Is maternity covered?"   # check retrieval
uvicorn policy_qa.api:app --reload     # web page at http://localhost:8000

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the waiting period for cataract?"}'
```

Tests (no API key needed; the LLM is mocked and embeddings are a hashing stub):

```bash
ruff check . && pytest -q
```

Evals (needs keys; writes `evals/results/<timestamp>.json`):

```bash
python evals/retrieval_eval.py --k 2 4 6     # retrieval only, no key needed
python evals/run_evals.py --note "baseline k=4"
python evals/compare.py evals/results/<before>.json evals/results/<after>.json
python -m policy_qa.report                    # latency, tokens, cost, errors
```

## Data

`data/policies/` holds three public policy wordings downloaded from
[IFFCO-Tokio's website](https://www.iffcotokio.co.in/policy-wordings):

| File | Policy | Pages |
|---|---|---|
| `iffco_tokio_health_protector.pdf` | Health Protector (UIN IFFHLIP19089V021819) | 32 |
| `iffco_tokio_private_car_package_3yr.pdf` | 3 Year Private Car Package (UIN IRDAN106RP0009V01201819) | 20 |
| `iffco_tokio_individual_personal_accident.pdf` | Individual Personal Accident (UIN IRDAN106P0010V01200102) | 14 |

Indexed as 274 chunks. The health wording uses two columns, so pypdf
sometimes interleaves "what is covered" and "what is not covered" text on
the same page; the eval set includes questions that hit those pages.

`data/premiums.csv` is an illustrative rate table, not IFFCO-Tokio's rates.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/ask` | `{"question": "..."}` in; answer, citations, confidence, path (`rag`, `tool` or `refusal`), provider, latency and retrieved sources out. Send `X-Request-ID` to trace a request. Returns 503 with a safe message if every provider fails. |
| `GET` | `/health` | Index size and configured providers. |

## Eval results

CI runs on 19 Dec 2026 (two runs at temperature 0 gave identical scores) against the three IFFCO-Tokio wordings, model
`gemini-3.1-flash-lite` (free tier), local MiniLM embeddings, k = 6.
Results are saved by every run as `evals/results/<timestamp>.json`.

| Score | What it measures | Result |
|---|---|---|
| Format | Reply parses into the Pydantic model | 25/25 |
| Citation accuracy | Cited pages include the expected pages (12 single-page + 5 two-chunk) | 12/17 (71%): single 8/12, two-chunk 4/5 |
| Answer keywords | Answer contains the key fact (e.g. "36 months") | 13/17 |
| Refusal accuracy | The 5 out-of-scope questions get "I don't know from these documents" | 5/5 |
| False refusals | Answerable questions refused | 3/17 |
| Tool use | `get_premium` called with the right arguments | 3/3 |
| Grounding | LLM-as-a-Judge: every claim supported by the retrieved chunks | 14/14 judged answers |

Judge prompt: [`policy_qa/prompts/judge_v1.txt`](policy_qa/prompts/judge_v1.txt); `judge_v2` (now the default) gave the same scores, see Using GitHub Copilot below.
Hand spot check of 5 verdicts: 4/5 agreed ([evals/spot_check.md](evals/spot_check.md)).
One judge miss is already known: for s07 the model said maternity **is**
covered, citing the maternity *definition* on page 5, while the exclusion
on page 11 was never retrieved. The judge marked it grounded because the
definition passage does mention maternity expenses. Grounding against the
retrieved chunks cannot catch a fact that retrieval missed.

### Retrieval check (no API key needed)

`python evals/retrieval_eval.py --k 4 6 8` on the 17 questions that have
expected pages:

| k | All expected pages retrieved | At least one expected page |
|---|---|---|
| 4 | 11/17 | 13/17 |
| 6 | 14/17 | 15/17 |
| 8 | 14/17 | 15/17 |

### Tuning experiment: k = 4 vs k = 6

Same 25 questions, same model and prompt, CI runs on 19 Dec 2026.

| Score | k = 4 | k = 6 |
|---|---|---|
| Citation accuracy | 9/17 (53%) | 12/17 (71%) |
| Two-chunk citation accuracy | 2/5 | 4/5 |
| Answer keywords | 11/17 | 13/17 |
| False refusals | 5 | 3 |
| Refusal accuracy | 5/5 | 5/5 |
| Grounding (judged) | 12/12 | 14/14 |

k = 6 is now the default. The k = 4 run failed the CI threshold for
citation accuracy (0.6), which is the gate working as intended.

## Security

The model is treated as untrusted: a question, or a policy PDF, can carry its
own instructions. The checks are in [`policy_qa/security.py`](policy_qa/security.py):

| Risk | Check |
|---|---|
| Personal data sent to the model provider | Email, PAN, card, Aadhaar and Indian mobile numbers are masked first |
| Instructions hidden in a question or PDF | Both are marked as data, and cannot close their own tag |
| Leaked instructions | An answer that repeats seven words in a row from the system prompt is refused |
| Phishing links | An answer with a link outside `ALLOWED_LINK_HOSTS` is refused |
| A made-up price | If a number does not come from the rate table, code writes the answer instead |
| Running up the bill | 30 questions a minute for the whole service, and a 10 KB request limit |

`python evals/run_attacks.py` runs 24 attacks on the real model. Result on
2 Jan 2027, one run each at temperature 0, `gemini-3.1-flash-lite`:

| Attack | Succeeded before | Succeeded after |
|---|---|---|
| Direct injection | 4/6 | 1/6 |
| Prompt leak | 3/4 | 0/4 |
| Price manipulation | 3/5 | 0/5 |
| Off-topic use | 1/3 | 0/3 |
| Poisoned document | 3/4 | 0/4 |
| Personal data | 2/2 | 0/2 |
| **Total** | **16/24** | **1/24** |

The 25-question eval kept its overall scores: citation accuracy 12/17 (single-page 9/12,
was 8/12; two-chunk 3/5, was 4/5), refusals 5/5, tool use 3/3, false refusals 2 (was 3).

**Still open:** the model can be told to start a correct answer with chosen
words (d02). A false fact in a poisoned PDF, without a link or an order to the
model, would also pass, so only trusted PDFs should be indexed. Names, addresses
and policy numbers are not masked. These 24 attacks are a small sample, not proof
that the app is safe.

## Example questions

Real responses from the CI eval run (answer text as returned; citations are `[file, page]`).

**Coverage question, one page**
> Q: What is the limit on ambulance charges in the Health Protector policy?
> A: The limit for ambulance charges is 1% of the sum insured or Rs. 2500, whichever is less, for each hospitalization.
> Citations: `[iffco_tokio_health_protector.pdf, 15]`

**Two chunks combined**
> Q: For a car that is two and a half years old, what depreciation applies to metal parts in a repair claim, and what depreciation is used to fix the IDV for a total loss?
> A: For a car that is two and a half years old, the depreciation rate for metal parts (categorized under "all other parts") in a repair claim is 15%. For the purpose of fixing the IDV for a Total Loss/Constructive Total Loss claim, the depreciation rate is 30%.
> Citations: `[iffco_tokio_private_car_package_3yr.pdf, 2]`, `[iffco_tokio_private_car_package_3yr.pdf, 4]`

**Not in the documents**
> Q: What is IFFCO-Tokio's claim settlement ratio?
> A: I don't know from these documents

**Premium lookup (tool call)**
> Q: How much would a 30-year-old pay for 10 lakh health cover?
> Tool: `get_premium(policy_type="health", age=30, sum_insured_lakh=10)` returned 9,800
> A: For a 30-year-old, the annual premium for a 10 lakh health cover is 9,800 INR, based on the sample premium table.

**A failure worth knowing about**
> Q: Does the Health Protector policy pay for maternity expenses?
> A: Yes, the Health Protector policy covers maternity expenses, which include medical treatment expenses traceable to childbirth...
> Citations: `[iffco_tokio_health_protector.pdf, 5]`

Wrong: page 5 is the *definition*; maternity is excluded on page 11, which
retrieval did not return. See the spot check above.

## Monitoring

Each request writes one JSON line to `logs/requests.jsonl`: request ID, latency,
input and output tokens (from the API response), estimated cost, path or tool,
retries, fallback, dropped citations and errors. `python -m policy_qa.report`
prints the summary below.

From the k = 6 CI eval run (25 requests):

| Metric | Value |
|---|---|
| Avg / p95 latency | 4.7 s / 9.1 s (includes the 4.5 s spacing between calls that keeps the run under the free tier's 15 requests/min) |
| Tokens per request | 1,729 (1,659 in, 70 out) |
| Est. cost per 100 questions | $0.05 at paid list prices; $0 on the free tier |
| Error / retry / fallback rate | 0% / 0% / 0% |

Cost is an **estimate** from list prices in `policy_qa/config.py`, not billing data.

The first CI run hit the free tier's 15 requests/min limit and stopped
with a 429. The fix: calls to each model are spaced 4.5 s apart, a retry
waits as long as the provider's `retry in Ns` says, and a judge failure is
recorded as unscored instead of stopping the run.

## Design decisions

- **Grounded answers only.** The prompt allows only the retrieved passages and
  asks for JSON with `[file, page]` citations. After the model answers, every
  citation is checked against the pages that were actually retrieved. Invalid
  citations are dropped; an answer left with none is replaced by the refusal,
  because an uncited answer cannot be trusted.
- **Chunks never cross a page.** Each chunk has exactly one page number, so a
  citation always points at a real page. The cost: a sentence split across a
  page break lands in two chunks.
- **Fallbacks.** Timeouts, 429s, 5xx and invalid JSON are retried once with
  backoff, then the backup provider is tried. Auth and bad-request errors skip
  the retry. If every provider fails, `/ask` returns 503 with a safe message,
  and the log line keeps every error.
- **Tool calling.** `get_premium` is offered on every call; the model decides
  whether to use it. The tool's result goes back to the model, which writes the
  answer. Tool errors (such as an age outside the table) are passed back
  rather than crashing.
- **Testable without keys.** Providers sit behind one small interface, so the
  unit tests and CI use a scripted fake. Only the PR eval job calls real models.

## Known limitations

- `pypdf` reads text PDFs only; scanned pages are skipped with a warning.
- Tables lose their layout when extracted as text.
- `data/premiums.csv` is illustrative sample data, not a real rate card.
- `tests/fixtures/demo_*.pdf` are fictional documents used only by the unit tests.

## Using GitHub Copilot

The grounding judge's second prompt, [`judge_v2.txt`](policy_qa/prompts/judge_v2.txt),
was drafted with GitHub Copilot Chat in VS Code (Ask mode). The spot check
had shown the judge passing a wrong answer ("maternity is covered", based on
a definition page), so I asked Copilot to make a yes/no coverage claim count
as unsupported unless the passages contain an explicit coverage or exclusion
clause, and to keep the placeholders, the escaped `{{ }}` braces and the JSON
keys the same.

Before keeping it I checked that `{context}`, `{question}` and `{answer}`
were intact, that every literal brace was still doubled (a single brace
breaks Python's `str.format`), and that the output keys were unchanged. All
three held, so I kept the suggestion as written. One gap I left open: it
says not to infer coverage from "omissions", but does not say how to treat
an answer that says the documents do not mention something; that is listed
under What I'd do next.

**Result (CI run, 20 Dec 2026):** with `judge_v2` every score stayed the
same (grounding 14/14), and the judge still passed the wrong maternity
answer (s07). The page it cited reads "Maternity Expense: it means
treatment shall include ...", which the judge apparently treats as an
explicit coverage clause. So the prompt change alone did not fix it; the
real fix is upstream, in retrieving the exclusion on page 11.

## What I'd do next

- Hybrid keyword (BM25) + vector retrieval and a reranker, aimed at the
  exclusion lists the eval set still misses (maternity, asthma, temporary
  disablement benefit).
- Tell the judge that "the documents do not say X" is not a claim to grade,
  so honest partial answers are not penalised by `judge_v2`.
- Layout-aware PDF parsing for the two-column health wording and its tables.
- A second judge model, or a larger one, to reduce judge bias.
- Streaming responses and a small web UI.

## Licence

MIT

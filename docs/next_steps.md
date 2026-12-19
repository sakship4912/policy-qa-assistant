# What is left to do by hand

Done already: real policy wordings in `data/policies/`, the 25 eval
questions rewritten for them with page numbers checked against the PDFs,
the retrieval check in the README, and model IDs checked against the
providers' docs (Gemini `gemini-3.1-flash-lite`, Groq `llama-3.3-70b-versatile`).

These steps need you, your accounts or your judgement:

1. **Read and run everything.** Go file by file in the order of the build plan
   (chunking, ingest, retrieve, prompting, assistant, api, tools, llm, evals).
   You should be able to explain every design choice in an interview.
2. **Keys.** Copy `.env.example` to `.env`; add a Gemini key from Google AI
   Studio, and a Groq key as backup. Never commit `.env`.
3. **Run the evals** (`python evals/run_evals.py --note "baseline k=4"`), then
   `TOP_K=6 python evals/run_evals.py --note "k=6"`, and compare them with
   `evals/compare.py`. Fill in the README tables with the numbers you get.
4. **Spot-check 5 judge verdicts** in `evals/spot_check.md`. This one has to be
   your own judgement.
5. **GitHub.** Create the public repo, push, and add `GEMINI_API_KEY` and
   `BACKUP_API_KEY` as Actions secrets. Open a PR to see the eval job run.
6. **Copilot.** Use it for the changes you make from here, and record one or two
   suggestions you rejected or corrected in the README.
7. **Screen recording** of a few `/ask` calls for the README.

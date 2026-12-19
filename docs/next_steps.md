# What is left to do by hand

Done already: real policy wordings in `data/policies/`, the 25 eval
questions rewritten for them with page numbers checked against the PDFs,
the retrieval check in the README, and model IDs checked against the
providers' docs (Gemini `gemini-3.1-flash-lite`, Groq `llama-3.3-70b-versatile`).

These steps need you, your accounts or your judgement:

1. **Read and run everything.** Go file by file in the order of the build plan
   (chunking, ingest, retrieve, prompting, assistant, api, tools, llm, evals).
   You should be able to explain every design choice in an interview.
2. **Keys for local runs.** Copy `.env.example` to `.env` and add the same Gemini
   key (and a Groq key as backup). Never commit `.env`.
3. **Run the evals** (`python evals/run_evals.py --note "baseline k=4"`), then
   `TOP_K=6 python evals/run_evals.py --note "k=6"`, and compare them with
   `evals/compare.py`. Fill in the README tables with the numbers you get.
4. **Spot-check 5 judge verdicts** in `evals/spot_check.md`. This one has to be
   your own judgement.
5. **GitHub.** Done: the repo is public and `GEMINI_API_KEY` is an Actions
   secret, so every pull request runs the eval suite. Add `BACKUP_API_KEY`
   (Groq, free) to test the fallback with a real second provider.
6. **Copilot.** Use it for the changes you make from here, and record one or two
   suggestions you rejected or corrected in the README.
7. **Screen recording** of a few `/ask` calls for the README.

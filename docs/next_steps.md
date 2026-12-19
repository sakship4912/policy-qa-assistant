# What is left to do by hand

Done: real policy wordings, 25-question eval set, CI with unit tests on every
push and the eval suite on pull requests, real eval numbers, the k = 4 vs
k = 6 tuning experiment, monitoring numbers, and a 5-verdict judge spot check.

Left for you:

1. **Read and run everything locally.** Go file by file (chunking, ingest,
   retrieve, prompting, assistant, api, tools, llm, evals) until you can
   explain every design choice in an interview. Copy `.env.example` to
   `.env`, add your Gemini key, then `python -m policy_qa.ingest --reset` and
   `uvicorn policy_qa.api:app --reload`.
2. **Copilot.** Use it for your next change (for example the judge prompt fix
   in "What I'd do next") and record one or two suggestions you rejected or
   corrected in the README's "Using GitHub Copilot" section.
3. **Optional:** a Groq key as the `BACKUP_API_KEY` secret, a short screen
   recording for the README, pin the repo, add it to LinkedIn Featured.

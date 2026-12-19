# Architecture

```mermaid
flowchart LR
  subgraph Index["Indexing (once): python -m policy_qa.ingest"]
    PDF[Policy PDFs] --> PARSE[pypdf: text per page]
    PARSE --> CHUNK[Chunks: 800 chars, 100 overlap, one page each]
    CHUNK --> EMB[Embeddings: MiniLM ONNX or Gemini]
    EMB --> DB[(Chroma on disk)]
  end

  subgraph Ask["Each question: POST /ask"]
    Q[Question] --> API[FastAPI: validation, request ID]
    API --> RET[Retrieve top k chunks]
    DB --> RET
    RET --> LLM{Gemini, tool available}
    LLM -- JSON answer --> VAL[Pydantic validation + citation check]
    LLM -- get_premium call --> TOOL[premiums.csv lookup] --> LLM2[Model writes answer from tool result] --> VAL
    LLM -. timeout / 429 / bad JSON .-> RETRY[Retry once, then backup provider]
    RETRY -.-> VAL
    VAL --> RESP[Answer + citations]
    VAL --> LOG[logs/requests.jsonl: latency, tokens, est. cost, path, errors]
  end
```

# Multilingual RAG — Cohere Demo

A multilingual Retrieval-Augmented Generation pipeline with a live streaming UI, built entirely on Cohere's API stack.

## What it shows

An English query can surface Spanish and Japanese documents as the top results — because `embed-multilingual-v3.0` maps all languages into a single shared semantic space. No translation step. The UI makes this visible in real time.

```
User query (any language)
       │
       ▼
embed-multilingual-v3.0   ← embeds query + 15 docs (EN/ES/JA) at startup
       │
       ▼
Cosine similarity (numpy) ← top 5 candidates, no vector DB needed
       │
       ▼
rerank-multilingual-v3.0  ← reranks to top 3 by precise relevance score
       │
       ▼
command-r-plus-08-2024 (streaming) ← generates grounded answer, streamed token-by-token
       │
       ▼
Live UI: pipeline lights up step by step, answer streams in
```

## Setup

```bash
pip install cohere fastapi uvicorn numpy
export COHERE_API_KEY="your-key-here"
```

## Run

```bash
uvicorn main:app --reload
# open http://localhost:8000
```

Documents are embedded once on startup (~1s). Each query then runs embed → retrieve → rerank → stream in real time.

## Files

| File | Purpose |
|------|---------|
| `main.py` | FastAPI backend — SSE streaming endpoint, cosine retrieval, Cohere API calls |
| `index.html` | Single-file frontend — pipeline visualization, live token streaming |
| `rag_demo.py` | Original CLI version (no server needed) |

## Demo queries to try

These are chosen to show cross-lingual retrieval — an English question surfaces Japanese or Spanish docs as top results:

- *"How does the on-call incident process work?"* → top result is usually `ja-2` (Japanese)
- *"What security model is used for internal APIs?"* → surfaces `ja-1` (zero-trust, Japanese)
- *"How is log retention handled for compliance?"* → surfaces `es-5` (ELK stack, Spanish)
- *"Explain the CI/CD deployment pipeline"* → surfaces `es-3` (GitLab CI, Spanish)

## Architecture notes

| Choice | Reason |
|--------|--------|
| `embed-multilingual-v3.0` with `input_type` | Separate query/document input types improve retrieval quality in v3 models |
| Numpy cosine similarity | No vector DB needed for small corpora — keeps the demo self-contained |
| `rerank-multilingual-v3.0` | Second-stage reranker applies a stronger relevance signal than embedding distance alone |
| `command-r-plus-08-2024` with `preamble` | Best Cohere model for grounded RAG; preamble injects context without polluting chat history |
| SSE streaming | `chat_stream` + `StreamingResponse` + `EventSource` — answer appears token-by-token |

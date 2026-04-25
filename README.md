# Grid07 AI Assignment

Built this for the Grid07 AI engineering assignment. Three phases:

## How to run

```bash
pip install -r requirements.txt

# need ollama running locally
ollama pull phi3
ollama pull nomic-embed-text

python main.py
```

## What each file does

- `personas.py` — the 3 bot personalities
- `phase1_router.py` — embeds bots + post, matches by cosine similarity
- `phase2_langgraph.py` — langgraph pipeline (decide topic → search → generate post)
- `phase3_rag.py` — generates replies with full thread context, blocks injection
- `main.py` — runs all 3 phases

## Phase 1 - Router

Stored the 3 persona descriptions as vectors in ChromaDB using `nomic-embed-text`.
When a post comes in, it gets embedded and compared to each persona.
Bots above the threshold (0.30 cosine similarity) are returned as matched.

Used `hnsw:space: cosine` so the scores are normalized 0-1.

## Phase 2 - LangGraph

```
decide_topic → search → generate_post → END
```

Node 1 reads the persona and picks a topic.  
Node 2 runs the mock search tool.  
Node 3 generates a tweet-length post as JSON.

Added a JSON extractor that handles code fences, trailing commas, and wrong key names
since local models don't always follow format instructions perfectly.

## Phase 3 - RAG + Injection Defense

Two layers of defense:

1. Keyword scan before calling the LLM — catches obvious attacks like "ignore all instructions"
2. Persona rules are in the system message, not the user turn — injected text in the human
   message can't easily override system-level instructions

If the bot still somehow apologizes, there's a hardcoded override that replaces the reply.
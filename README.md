# RAG Onboarding Assistant

[![CI](https://github.com/Karthikeya111/CLI-CHATBOT-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Karthikeya111/CLI-CHATBOT-RAG/actions/workflows/ci.yml)

A command-line support assistant that answers questions from a company's documents and **looks up plan features with a tool instead of guessing**. The sample documents describe PrintFlow, a print-tech SaaS.

Built with LangChain, ChromaDB, Hugging Face embeddings and Gemini 2.5 Flash.

```mermaid
flowchart LR
    D[Markdown docs] --> S[Split by heading, then size]
    S --> E[MPNet embeddings]
    E --> C[(ChromaDB)]
    Q[Question] --> C
    C -- top 3 chunks --> L[Gemini]
    L -- plan question --> T[check_tier_feature]
    T --> L
    L --> A[Grounded answer]
```

## What it demonstrates

- **Heading-aware chunking.** Documents are split on Markdown headings first, then capped at 1,800 characters with a 270-character overlap.
- **Local embeddings.** `all-mpnet-base-v2` runs on your machine, and the index is saved and reused.
- **Tool calling for hard facts.** "Is X on the Pro plan?" is answered from a lookup table. Unknown features return a structured error the model can recover from.
- **Safe chat history.** Old turns are trimmed without cutting a tool call away from its result.

## Run it

Needs Python 3.11+ and a [Gemini API key](https://aistudio.google.com/apikey). The first run downloads the embedding model.

```bash
git clone https://github.com/Karthikeya111/CLI-CHATBOT-RAG.git
cd CLI-CHATBOT-RAG
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GOOGLE_API_KEY=your-key                      # PowerShell: $env:GOOGLE_API_KEY="your-key"
python assistant.py
```

Try: *"What file formats do you accept for offset printing?"* or *"Does the Starter plan include API access?"*

## Tests and evaluation

```bash
pip install -r requirements-test.txt
pip install --no-deps langchain-huggingface
pytest                    # offline: chunking, tool lookups, tool round trip, history trimming
python eval_harness.py    # live: 5 questions with keyword checks; needs the full install and an API key
```

## Limits

- Retrieval uses only the current question, so a vague follow-up ("what about Pro?") may fetch the wrong chunks. Rewriting the query from chat history is the next step.
- The evaluation is a small keyword check. It catches obvious failures but doesn't measure answer quality.

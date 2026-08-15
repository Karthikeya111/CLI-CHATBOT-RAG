# PrintFlow Onboarding Assistant

## Design Notes

**LLM:** Google Gemini (`gemini-2.5-flash`) via LangChain's `ChatGoogleGenerativeAI`. The app expects `GOOGLE_API_KEY`.

**Framework choice:** I used LangChain primitives for the full retrieval flow: `Document` objects, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, `Chroma`, and a simple prompt + model chain. That keeps the pipeline easy to read and makes each step explicit.

**Vector store:** ChromaDB, persisted locally under `.chroma_db/`. The first run builds the index; later runs reuse it.

**Embeddings:** `sentence-transformers/all-mpnet-base-v2`, loaded locally through LangChain's HuggingFace embeddings wrapper. I switched from MiniLM to MPNet to improve semantic retrieval quality on the onboarding docs, even though it is a larger model.

**Chunking:** `RecursiveCharacterTextSplitter` with 1800-character chunks and 270 characters of overlap. The docs are short and structured, so heading-aware splitting keeps related facts together while overlap protects answers near chunk edges.

**Retrieval:** top-3 similarity matches per query using Chroma's vector search, not keyword matching.

**Tool use:** `check_tier_feature` is exposed to Gemini through LangChain's `bind_tools`. The model is instructed to call it for any plan/feature availability question so the tier logic stays authoritative.

**Assumptions:** the grader can install Python packages from `requirements.txt` and has internet access on first run so the embedding model can download from Hugging Face.

**Known limitation:** retrieval is per-question and does not rewrite follow-up queries, so a very vague follow-up may sometimes need a clearer question to get the best match.

---

# How to Run

## 1. Prerequisites

- Python 3.11 or 3.12
- Internet access on the first run
- A Google Gemini API key

The application uses `gemini-2.5-flash` through LangChain's `ChatGoogleGenerativeAI`.

## 2. Create a virtual environment

Run the following from the `submission` directory.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

From the `submission` directory:

### Windows PowerShell

```powershell
pip install -r starter\requirements.txt
```

### Linux / macOS

```bash
pip install -r starter/requirements.txt
```

## 4. Set the Gemini API key

The application expects the `GOOGLE_API_KEY` environment variable.

### Windows PowerShell

```powershell
$env:GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
```

### Linux / macOS

```bash
export GOOGLE_API_KEY="YOUR_GEMINI_API_KEY"
```

Do not hard-code the API key into the source code.

## 5. Run the chatbot

Run the application from the `submission` directory.

### Windows PowerShell

```powershell
python starter\solution.py
```

### Linux / macOS

```bash
python starter/solution.py
```

The first run downloads the `sentence-transformers/all-mpnet-base-v2` embedding model and builds the local ChromaDB index. Internet access is therefore required on the first run.

The application then starts an interactive conversation:

```text
PrintFlow Onboarding Assistant
Type your question or 'exit' to quit.

You:
```

Enter questions normally, for example:

```text
You: What file formats do you accept for offset printing?
```

To end the conversation:

```text
You: exit
```

The conversation history is kept in memory and is cleared when the application exits. The ChromaDB knowledge base is persisted locally and reused on subsequent runs.

## 6. Run the evaluation harness

The project includes an evaluation harness for testing the required functionality.

From the `submission` directory, with the virtual environment activated and `GOOGLE_API_KEY` configured:

```powershell
python eval_harness.py
```

The harness automatically imports the implementation from `starter/solution.py` and runs the predefined evaluation questions.

A successful evaluation displays results such as:

```text
Q1 [PASS]: ...
Q2 [PASS]: ...
Q3 [PASS]: ...
```

No interactive input is required when running the evaluation harness.

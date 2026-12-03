"""
PrintFlow Onboarding Assistant — clean RAG chatbot with LangChain tool use

Pipeline:
  1. Load the markdown docs in data/.
  2. Split them into overlapping chunks with LangChain's text splitter.
  3. Embed chunks locally with HuggingFace embeddings and store them in a
     persistent ChromaDB collection.
  4. On each question, run vector similarity search, pass the top matches to
     Gemini through LangChain, and let the model call the `check_tier_feature`
     tool when needed.

Required env var (do NOT hardcode keys):
  GOOGLE_API_KEY — Gemini API key, https://aistudio.google.com/apikey
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
CHROMA_DIR = Path(__file__).resolve().parent / ".chroma_db"
COLLECTION_NAME = "printflow_docs"

# MPNet retrieves better than MiniLM on these docs, at the cost of a larger download.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

GEMINI_MODEL = "gemini-2.5-flash"
TEMPERATURE = 0.2

# Chunking: long enough to keep related policy details together, with overlap to
# protect answers near chunk boundaries.
CHUNK_SIZE_CHARS = 1800
CHUNK_OVERLAP_CHARS = 270

TOP_K = 3
HISTORY_TURNS = 6


# ---------------------------------------------------------------------------
# Step 1: Load, split, and index the documents
# ---------------------------------------------------------------------------

def load_markdown_documents() -> List[Document]:
    """Load Markdown files and split them by headings, then by size."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    md_files = sorted(DATA_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {DATA_DIR}")

    # First preserve Markdown structure such as:
    # ## Support
    # ### Plans
    # ### Billing
    #
    # This keeps related information under the same heading together.
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ],
        strip_headers=False,
    )

    # Then enforce the required chunk size and overlap.
    chunk_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_CHARS,
        chunk_overlap=CHUNK_OVERLAP_CHARS,
        separators=["\n\n", "\n", " ", ""],
    )

    documents: List[Document] = []

    for path in md_files:
        content = path.read_text(encoding="utf-8")

        # Split according to Markdown headings first.
        sections = header_splitter.split_text(content)

        # Apply the 1800-character limit only when a section is large.
        chunks = chunk_splitter.split_documents(sections)

        for index, document in enumerate(chunks):
            document.metadata.update(
                {
                    "source": path.name,
                    "chunk_index": index,
                }
            )
            documents.append(document)

    return documents


def build_embeddings() -> HuggingFaceEmbeddings:
    """Create the local HuggingFace embedding model used for retrieval."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


def load_or_create_vectorstore() -> Chroma:
    """
    Load the persistent Chroma collection or build it on first run.

    Chroma persists locally, so the markdown docs are indexed once and then
    reused on later launches.
    """
    embeddings = build_embeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
        # Embeddings are unit-normalized (normalize_embeddings=True) specifically so
        # cosine similarity is meaningful. Chroma's HNSW space defaults to squared L2,
        # which is only *monotonically* consistent with cosine on unit vectors — this
        # makes the intended metric explicit instead of relying on that side effect.
        collection_metadata={"hnsw:space": "cosine"},
    )

    existing_count = vectorstore._collection.count()  # Chroma collection count
    if existing_count == 0:
        documents = load_markdown_documents()
        vectorstore.add_documents(documents)
        persist = getattr(vectorstore, "persist", None)
        if callable(persist):
            persist()
        print(
            f"Indexed {len(documents)} chunks from "
            f"{len(set(doc.metadata['source'] for doc in documents))} documents."
        )
    else:
        print(f"Loaded existing index ({existing_count} chunks) from {CHROMA_DIR}")

    return vectorstore


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class Retriever:
    """Small wrapper around LangChain Chroma similarity search."""

    def __init__(self, vectorstore: Chroma):
        self.vectorstore = vectorstore

    def search(self, query: str, k: int = TOP_K) -> List[RetrievedChunk]:
        matches = self.vectorstore.similarity_search_with_score(query, k=k)
        chunks: List[RetrievedChunk] = []
        for doc, score in matches:
            chunks.append(
                RetrievedChunk(
                    text=doc.page_content,
                    source=doc.metadata.get("source", "unknown"),
                    score=float(score),
                )
            )
        return chunks


def load_and_index_documents() -> Retriever:
    """
    Compatibility helper for the eval harness.

    It builds or loads the local vector store and returns a retriever wrapper.
    """
    return Retriever(load_or_create_vectorstore())


# ---------------------------------------------------------------------------
# Step 2: Tool
# ---------------------------------------------------------------------------

# Source of truth for which plans include which features.
FEATURE_PLAN_MAP = {
    "api_access":         ["pro", "enterprise"],
    "webhooks":           ["pro", "enterprise"],
    "vdp":                ["pro", "enterprise"],
    "physical_proofs":    ["pro", "enterprise"],
    "rush_turnaround":    ["pro", "enterprise"],
    "sso":                ["enterprise"],
    "custom_die_cutting": ["enterprise"],
    "foil_stamping":      ["enterprise"],
    "net_30_invoicing":   ["enterprise"],
    "unlimited_jobs":     ["enterprise"],
}

# Making the model aware of common aliases for features, so it can call the tool correctly.
FEATURE_ALIASES = {
    "variable_data_printing": "vdp",
    "variable_data_printing_vdp": "vdp",
    "variable_data_printing_(vdp)": "vdp",
    "vdp": "vdp",
}
@tool
def check_tier_feature(feature: str, tier: str) -> str:
    """
    Authoritatively check whether a specific PrintFlow feature is available on
    a specific subscription tier.

    The assistant should call this for any yes/no question about plan features.
    """
    feature_key = (
        feature.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    feature_key = FEATURE_ALIASES.get(feature_key, feature_key)

    tier_key = tier.strip().lower()

    # Return a structured error instead of raising: an unrecognized feature name
    # or tier is expected model input (e.g. "physical proof" vs "physical_proofs"),
    # not a program bug, so the model should see it and recover conversationally
    # rather than the whole turn failing with an uncaught exception.
    if feature_key not in FEATURE_PLAN_MAP:
        return json.dumps(
            {
                "error": "unknown_feature",
                "requested_feature": feature,
                "known_features": sorted(FEATURE_PLAN_MAP),
            }
        )
    if tier_key not in ("starter", "pro", "enterprise"):
        return json.dumps(
            {
                "error": "unknown_tier",
                "requested_tier": tier,
                "known_tiers": ["starter", "pro", "enterprise"],
            }
        )

    available = tier_key in FEATURE_PLAN_MAP[feature_key]
    return json.dumps(
        {
            "feature": feature_key,
            "tier": tier_key,
            "available": available,
        }
    )


# Belt-and-suspenders: even though check_tier_feature now returns structured
# errors instead of raising, keep LangChain's own tool-error handling on so any
# unexpected exception becomes a ToolMessage the model can see instead of an
# uncaught exception that kills the whole ask() call (see main()'s bare except).
check_tier_feature.handle_tool_error = True


# ---------------------------------------------------------------------------
# Step 3: Assistant
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTION = """You are the PrintFlow Onboarding Assistant, a support bot for
PrintFlow, a print-tech SaaS platform.

Rules:
- Answer ONLY using the retrieved document context provided in each turn and,
  when relevant, the result of the check_tier_feature tool. Do not use outside
  knowledge.
- For any question about whether a plan/tier includes a feature (for example,
  "does Starter include X" or "can I do Y on Pro"), call the check_tier_feature
  tool rather than inferring the answer yourself, even if the context also
  mentions it. Use the tool's result as the source of truth.
- If the answer isn't in the provided context or tool results, say you don't
  know and suggest contacting support@printflow.io rather than guessing.
- Be concise, direct, and grounded. Mention the relevant tier when useful.
"""

CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        MessagesPlaceholder("history"),
        (
            "human",
            "Retrieved context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer using only the context above.",
        ),
    ]
)


def _format_retrieved_context(chunks: List[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant context retrieved."

    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {index} | Source: {chunk.source} | Score: {chunk.score:.4f}]\n"
            f"{chunk.text}"
        )
    return "\n\n".join(blocks)


class Assistant:
    """RAG + tool-calling assistant backed by LangChain and Gemini."""

    def __init__(self, retriever: Retriever, history_turns: int = HISTORY_TURNS):
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GOOGLE_API_KEY is not set. Get a key at https://aistudio.google.com/apikey "
                "and run: export GOOGLE_API_KEY=your-key"
            )

        self.retriever = retriever
        self.history_turns = history_turns
        self.history: List[object] = []

        # LangChain chat model with explicit tool binding.
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            temperature=TEMPERATURE,
            api_key=api_key,
            max_retries=2,
        )
        self.llm_with_tools = self.llm.bind_tools([check_tier_feature])

    def ask(self, question: str) -> str:
        retrieved = self.retriever.search(question, k=TOP_K)
        context = _format_retrieved_context(retrieved)

        user_message = HumanMessage(
            content=(
                f"Retrieved context:\n{context}\n\n"
                f"Question: {question}\n\n"
                f"Answer using only the context above."
            )
        )
        prompt_history = self._recent_history()

        first_response = self.llm_with_tools.invoke(
            CHAT_PROMPT.invoke(
                {"history": prompt_history, "context": context, "question": question}
            )
        )

        if not getattr(first_response, "tool_calls", None):
            answer = self._message_text(first_response)
            self._store_turn(user_message, first_response)
            return answer

        tool_messages: List[ToolMessage] = []
        for tool_call in first_response.tool_calls:
            if tool_call["name"] != "check_tier_feature":
                continue
            tool_result = check_tier_feature.invoke(tool_call)
            tool_messages.append(
                tool_result
                if isinstance(tool_result, ToolMessage)
                else ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"],
                    name=tool_call["name"],
                )
            )

        # The system rules must be sent again here: this call bypasses CHAT_PROMPT.
        followup_messages = [
            SystemMessage(content=SYSTEM_INSTRUCTION),
            *prompt_history,
            user_message,
            first_response,
            *tool_messages,
        ]
        final_response = self.llm_with_tools.invoke(followup_messages)
        self._store_turn(user_message, first_response, tool_messages, final_response)
        return self._message_text(final_response)

    def _recent_history(self):
        # Keep only the last few turns to preserve chat continuity without
        # growing prompts indefinitely. A no-tool turn adds 2 messages
        # (Human, AI); a tool-use turn adds 4 (Human, AI-with-tool-call,
        # Tool, AI-final). A flat message-count slice can land inside a
        # tool-call/tool-result pair, which most chat APIs reject. Trim any
        # dangling ToolMessage (missing its tool-calling AIMessage) or
        # tool-calling AIMessage (missing its ToolMessage) off the front.
        limit = self.history_turns * 2
        truncated = self.history[-limit:]
        while truncated and isinstance(truncated[0], ToolMessage):
            truncated = truncated[1:]
        while (
            truncated
            and isinstance(truncated[0], AIMessage)
            and getattr(truncated[0], "tool_calls", None)
        ):
            truncated = truncated[1:]
        return truncated

    def _store_turn(self, *items):
        for item in items:
            if isinstance(item, list):
                self.history.extend(item)
            else:
                self.history.append(item)

    @staticmethod
    def _message_text(message) -> str:
        content = getattr(message, "content", "")
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text", "")))
                else:
                    parts.append(str(block))
            text = "".join(parts)
        else:
            text = str(content)
        return text.strip() or "(no response)"


def build_assistant(retriever: Retriever) -> Assistant:
    """Build and return the assistant."""
    return Assistant(retriever)


# ---------------------------------------------------------------------------
# Step 4: Chat loop
# ---------------------------------------------------------------------------

def main():
    try:
        print("Indexing documents...")
        retriever = load_and_index_documents()
        print("Building assistant...")
        assistant = build_assistant(retriever)
    except (FileNotFoundError, EnvironmentError) as exc:
        print(f"Startup failed: {exc}")
        sys.exit(1)

    print("\nPrintFlow Onboarding Assistant")
    print("Type your question or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            answer = assistant.ask(user_input)
        except Exception as exc:
            print(f"Assistant: Sorry, something went wrong ({exc}).")
            continue

        print(f"Assistant: {answer}\n")


if __name__ == "__main__":
    main()

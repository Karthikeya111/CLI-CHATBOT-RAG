"""Offline tests: no API key, embedding model or network needed."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import assistant as app


def check(feature, tier):
    return json.loads(app.check_tier_feature.invoke({"feature": feature, "tier": tier}))


@pytest.mark.parametrize("feature, tier, available", [
    ("api_access", "starter", False),
    ("API Access", "Pro", True),
    ("variable data printing", "pro", True),  # alias for vdp
    ("sso", "pro", False),
    ("sso", "enterprise", True),
])
def test_tier_lookup(feature, tier, available):
    assert check(feature, tier)["available"] is available


def test_tool_returns_structured_errors():
    assert check("teleportation", "pro")["error"] == "unknown_feature"
    assert check("sso", "platinum")["error"] == "unknown_tier"


def test_chunks_keep_source_and_size_limit():
    chunks = app.load_markdown_documents()
    assert {c.metadata["source"] for c in chunks} == {"onboarding_faq.md", "policies.md", "products.md"}
    assert all(len(c.page_content) <= app.CHUNK_SIZE_CHARS for c in chunks)


class FakeRetriever:
    def search(self, query, k):
        return [app.RetrievedChunk(text="Pro includes webhooks.", source="products.md", score=0.1)]


class FakeLLM:
    """Asks for the tool once, then answers. Records every request."""

    def __init__(self):
        self.requests = []

    def invoke(self, messages):
        messages = messages.to_messages() if hasattr(messages, "to_messages") else messages
        self.requests.append(messages)
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Yes, Pro includes webhooks.")
        return AIMessage(content="", tool_calls=[
            {"name": "check_tier_feature", "args": {"feature": "webhooks", "tier": "pro"}, "id": "call-1"},
        ])


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    assistant = app.Assistant(FakeRetriever())
    assistant.llm_with_tools = FakeLLM()
    return assistant


def test_tool_call_round_trip_keeps_system_rules(bot):
    assert bot.ask("Do I get webhooks on Pro?") == "Yes, Pro includes webhooks."
    first, second = bot.llm_with_tools.requests
    assert isinstance(first[0], SystemMessage)
    assert isinstance(second[0], SystemMessage)  # the follow-up must keep the grounding rules
    assert json.loads(second[-1].content)["available"] is True


def test_history_never_starts_inside_a_tool_call(bot):
    for _ in range(10):
        bot.ask("Do I get webhooks on Pro?")
        recent = bot._recent_history()
        assert len(recent) <= bot.history_turns * 2
        assert isinstance(recent[0], (HumanMessage, AIMessage))
        assert not getattr(recent[0], "tool_calls", None)

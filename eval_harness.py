"""
Simple eval harness — runs the assistant against a fixed set of Q&A pairs
and does a keyword-based check that the answer mentions the expected facts.

Usage:
    export GOOGLE_API_KEY=your-key
    python eval_harness.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "starter"))

from solution import build_assistant, load_and_index_documents  # noqa: E402

TEST_CASES = [
    {
        "question": "What file formats do you accept for offset printing?",
        "expect_any": ["pdf", "ai", "eps", "tiff"],
    },
    {
        "question": "Does the Starter plan include API access?",
        "expect_any": ["no", "not"],
    },
    {
        "question": "What happens if I exceed my job limit on the Starter plan?",
        "expect_any": ["block", "upgrade", "next billing"],
    },
    {
        "question": "How long are my uploaded files retained?",
        "expect_any": ["12 months"],
    },
    {
        "question": "Can I use variable data printing on a Pro plan?",
        "expect_any": ["yes"],
    },
]


def run():
    print("Indexing documents...")
    retriever = load_and_index_documents()
    print("Building assistant...\n")
    assistant = build_assistant(retriever)

    passed = 0
    for i, case in enumerate(TEST_CASES, start=1):
        answer = assistant.ask(case["question"])
        lowered = answer.lower()
        ok = any(kw in lowered for kw in case["expect_any"])
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"Q{i} [{status}]: {case['question']}")
        print(f"    Answer: {answer}\n")

    print(f"Result: {passed}/{len(TEST_CASES)} checks passed")


if __name__ == "__main__":
    run()

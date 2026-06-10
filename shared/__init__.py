"""Shared mock tools and config used by all three framework demos.

Keeping these in one place means the LangGraph, CrewAI, and AutoGen demos
all solve the *same* task with the *same* tools — so any difference you see
is a framework difference, not a task difference.
"""
import os
import textwrap

USE_REAL_LLM = os.environ.get("USE_REAL_LLM") == "1"
DEFAULT_MODEL = os.environ.get("MODEL", "gpt-4o-mini")


# --- Mock search tool -------------------------------------------------------
# A deterministic stand-in for a real web search so the agent loops are fully
# observable with no API key and no network. Swap for a real tool in prod.
_FAKE_INDEX = {
    "agentic ai": [
        "Agentic AI systems plan and execute multi-step tasks autonomously.",
        "Enterprises use agents for ops automation, support, and analytics.",
        "Key risks: reliability, guardrails, cost control, and observability.",
    ],
    "default": [
        "No specific notes found; returning general background.",
        "Topic appears to be emerging and fast-moving.",
    ],
}


def web_search(query: str) -> str:
    """Mock web search. Returns 2-3 short 'notes' for a query."""
    key = next((k for k in _FAKE_INDEX if k in query.lower()), "default")
    notes = _FAKE_INDEX[key]
    return "\n".join(f"- {n}" for n in notes)


# --- Guardrail --------------------------------------------------------------
def validate_summary(text: str) -> tuple[bool, str]:
    """Tiny output guardrail shared across demos."""
    if not text or len(text.strip()) < 40:
        return False, "Summary too short."
    if "TODO" in text or "lorem" in text.lower():
        return False, "Summary contains placeholder text."
    return True, "ok"


# --- Mock LLM ---------------------------------------------------------------
def mock_llm(prompt: str) -> str:
    """Deterministic mock completion so demos run offline."""
    if "summar" in prompt.lower():
        return textwrap.dedent(
            """\
            Summary: Agentic AI lets enterprises automate multi-step workflows
            by combining planning, tool use, and reflection. Adoption is rising
            across ops, support, and analytics, with the main challenges being
            reliability, guardrails, cost, and observability."""
        )
    return "Researched the topic and gathered relevant notes via web_search."

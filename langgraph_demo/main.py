"""LangGraph demo: an explicit StateGraph for research -> summarize.

LangGraph's model is a graph of nodes connected by edges, with a single
typed state object threaded through every node. This makes control flow
explicit and easy to reason about — you can see exactly where the agent
can branch, loop, or stop.

Run:  python -m langgraph_demo.main "your topic"
"""
import sys
from typing import TypedDict

from shared import web_search, validate_summary, mock_llm, USE_REAL_LLM


class State(TypedDict):
    topic: str
    notes: str
    summary: str
    valid: bool


def research_node(state: State) -> State:
    """Node 1: call the search tool and stash notes in shared state."""
    notes = web_search(state["topic"])
    return {**state, "notes": notes}


def summarize_node(state: State) -> State:
    """Node 2: turn notes into a structured summary."""
    prompt = f"Summarize these notes on '{state['topic']}':\n{state['notes']}"
    summary = _complete(prompt)
    ok, _ = validate_summary(summary)
    return {**state, "summary": summary, "valid": ok}


def _complete(prompt: str) -> str:
    if USE_REAL_LLM:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-4o-mini").invoke(prompt).content
    return mock_llm(prompt)


def build_graph():
    """Wire the nodes into a graph. Falls back to a plain runner if
    langgraph isn't installed, so the demo still runs anywhere."""
    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        return _fallback_runner

    g = StateGraph(State)
    g.add_node("research", research_node)
    g.add_node("summarize", summarize_node)
    g.set_entry_point("research")
    g.add_edge("research", "summarize")
    g.add_edge("summarize", END)
    return g.compile().invoke


def _fallback_runner(state: State) -> State:
    return summarize_node(research_node(state))


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "impact of agentic AI on enterprise ops"
    run = build_graph()
    result = run({"topic": topic, "notes": "", "summary": "", "valid": False})
    print(f"\n=== LangGraph demo ===\nTopic: {topic}\n")
    print(f"Notes:\n{result['notes']}\n")
    print(f"{result['summary']}\n")
    print(f"Guardrail passed: {result['valid']}")


if __name__ == "__main__":
    main()

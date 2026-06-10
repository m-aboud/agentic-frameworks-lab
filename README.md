# Agentic Frameworks Lab

Three small, runnable reference agents — one each in **LangGraph**, **CrewAI**, and **AutoGen** — built to compare how the major Python agent frameworks handle the same core problem: a multi-step research-and-summarize task with tool use.

The goal is a side-by-side, apples-to-apples look at orchestration style, state handling, and developer ergonomics across the three frameworks rather than three unrelated toy projects.

## Why this exists

Each framework solves agent orchestration differently:

| Framework | Mental model | State | Best at |
|-----------|--------------|-------|---------|
| **LangGraph** | Explicit graph of nodes + edges | Shared typed state object | Deterministic, branching control flow |
| **CrewAI** | Role-based "crew" of agents | Passed between tasks | Multi-agent collaboration with clear roles |
| **AutoGen** | Conversational message-passing | Conversation history | Free-form agent-to-agent dialogue |

All three demos implement the **same task**: take a topic, gather notes with a (mock) search tool, then produce a structured summary — so the differences you see are framework differences, not task differences.

## Layout

```
agentic-frameworks-lab/
├── langgraph_demo/    # StateGraph with research → summarize nodes
├── crewai_demo/       # Researcher + Writer agents in a sequential crew
├── autogen_demo/      # Two-agent conversational research loop
├── shared/            # Common mock tools + config
└── requirements.txt
```

## Running

Each demo is self-contained and runnable on its own:

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...        # or configure the model in shared/config.py

python -m langgraph_demo.main "impact of agentic AI on enterprise ops"
python -m crewai_demo.main "impact of agentic AI on enterprise ops"
python -m autogen_demo.main "impact of agentic AI on enterprise ops"
```

The demos default to a **mock LLM + mock search tool** so the agent loops, state transitions, and orchestration are fully observable without any API key or network access. Set `USE_REAL_LLM=1` to wire in a real model.

## What each demo shows

- **Tool use** — a shared `web_search` tool the agents call mid-loop
- **Multi-step reasoning** — gather → reflect → produce, not a single prompt
- **State / handoff** — how each framework moves data between steps
- **Guardrails** — basic output validation before the run is considered complete

## Status

Reference lab — kept intentionally small and readable. Each demo is ~80–120 lines so the orchestration is easy to follow end to end.

## License

MIT

"""CrewAI demo: a role-based crew (Researcher + Writer).

CrewAI's model is a team of agents, each with a role, goal, and backstory,
executing a list of tasks. Output flows from one task to the next. This
shines when you want clear division of labor between specialized agents.

Run:  python -m crewai_demo.main "your topic"
"""
import sys

from shared import web_search, validate_summary, mock_llm, USE_REAL_LLM


def run_with_crewai(topic: str):
    """Real CrewAI path — used when the package is installed."""
    from crewai import Agent, Task, Crew, Process
    from crewai.tools import tool

    @tool("web_search")
    def search_tool(query: str) -> str:
        """Search the web for notes on a query."""
        return web_search(query)

    researcher = Agent(
        role="Researcher",
        goal=f"Gather concise notes on {topic}",
        backstory="A meticulous analyst who pulls only what matters.",
        tools=[search_tool],
        verbose=False,
    )
    writer = Agent(
        role="Writer",
        goal="Turn research notes into a tight structured summary",
        backstory="An editor who writes clearly for busy executives.",
        verbose=False,
    )

    research_task = Task(
        description=f"Research '{topic}' using the web_search tool.",
        expected_output="3-5 bullet notes.",
        agent=researcher,
    )
    write_task = Task(
        description="Write a short structured summary from the notes.",
        expected_output="A 3-4 sentence summary.",
        agent=writer,
    )

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        verbose=False,
    )
    return str(crew.kickoff())


def run_fallback(topic: str):
    """No-dependency path so the demo runs anywhere. Mirrors the same
    two-role pipeline: Researcher gathers, Writer summarizes."""
    notes = web_search(topic)            # Researcher role
    prompt = f"Summarize these notes on '{topic}':\n{notes}"
    summary = mock_llm(prompt)           # Writer role
    return summary


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "impact of agentic AI on enterprise ops"
    print(f"\n=== CrewAI demo ===\nTopic: {topic}\n")
    try:
        if not USE_REAL_LLM:
            raise ImportError("using fallback by default")
        output = run_with_crewai(topic)
    except ImportError:
        output = run_fallback(topic)

    ok, msg = validate_summary(output)
    print(output)
    print(f"\nGuardrail passed: {ok} ({msg})")


if __name__ == "__main__":
    main()

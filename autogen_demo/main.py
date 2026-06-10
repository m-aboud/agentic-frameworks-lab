"""AutoGen demo: two agents in a conversational loop.

AutoGen's model is message-passing between agents. An assistant agent and a
user-proxy agent exchange messages until a stopping condition is met. Tools
are registered as functions the assistant can call. This is the most
free-form of the three — good for open-ended, dialogue-driven tasks.

Run:  python -m autogen_demo.main "your topic"
"""
import sys

from shared import web_search, validate_summary, mock_llm, USE_REAL_LLM, DEFAULT_MODEL


def run_with_autogen(topic: str):
    """Real AutoGen path — used when the package is installed."""
    from autogen import AssistantAgent, UserProxyAgent, register_function

    llm_config = {"config_list": [{"model": DEFAULT_MODEL}]}

    assistant = AssistantAgent(
        name="researcher",
        system_message=(
            "Research the topic with web_search, then write a short "
            "structured summary. Reply TERMINATE when the summary is done."
        ),
        llm_config=llm_config,
    )
    user = UserProxyAgent(
        name="user",
        human_input_mode="NEVER",
        is_termination_msg=lambda m: "TERMINATE" in m.get("content", ""),
        code_execution_config=False,
    )

    register_function(
        web_search,
        caller=assistant,
        executor=user,
        name="web_search",
        description="Search the web for notes on a query.",
    )

    user.initiate_chat(assistant, message=f"Summarize the topic: {topic}")
    return assistant.last_message()["content"]


def run_fallback(topic: str):
    """No-dependency path that mimics the assistant<->user turns:
    turn 1 the assistant calls the tool, turn 2 it summarizes."""
    transcript = []
    transcript.append(("user", f"Summarize the topic: {topic}"))

    # Turn 1: assistant decides to call the tool
    notes = web_search(topic)
    transcript.append(("assistant", f"Calling web_search...\n{notes}"))

    # Turn 2: assistant writes the summary, then signals done
    summary = mock_llm(f"Summarize these notes on '{topic}':\n{notes}")
    transcript.append(("assistant", summary + "\nTERMINATE"))

    for who, msg in transcript:
        print(f"[{who}] {msg}\n")
    return summary


def main():
    topic = sys.argv[1] if len(sys.argv) > 1 else "impact of agentic AI on enterprise ops"
    print(f"\n=== AutoGen demo ===\nTopic: {topic}\n")
    try:
        if not USE_REAL_LLM:
            raise ImportError("using fallback by default")
        output = run_with_autogen(topic)
    except ImportError:
        output = run_fallback(topic)

    ok, msg = validate_summary(output)
    print(f"Guardrail passed: {ok} ({msg})")


if __name__ == "__main__":
    main()

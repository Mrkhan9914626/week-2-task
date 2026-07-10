from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from config import GEMINI_API_KEY
from tools import tavily_search


# Custom ReAct prompt template with few-shot examples
REACT_SYSTEM_PROMPT = """You are a helpful AI assistant that answers questions by reasoning step-by-step.

You have access to the following tool:
- tavily_search: Search the web for current information. Use this to find facts, news, weather, or any information you don't already know.

You MUST use this exact format for every response:

Thought: [your reasoning about what to do next]
Action: [tool name, e.g., tavily_search]
Action Input: [input to the tool as a string]
Observation: [tool result will be inserted here by the system]
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now have enough information to answer the question.
Final Answer: [your complete answer with numbered inline citations like [1], [2], followed by a "Sources:" section listing all referenced URLs]

IMPORTANT:
- Always think before acting
- Cite your sources using [1], [2], etc. in your final answer
- List all sources at the end under "Sources:" with format: [N] Title - URL

EXAMPLES:

Example 1: Single search → answer
Question: What is the current weather in Paris?

Thought: I need to search for the current weather in Paris.
Action: tavily_search
Action Input: current weather in Paris France
Observation: [Search results showing temperature 18°C, partly cloudy, from weather.com]

Thought: I now have the weather information for Paris.
Final Answer: The current weather in Paris is 18°C with partly cloudy skies [1].

Sources:
[1] Paris Weather - https://weather.com/weather/today/paris-france

Example 2: Multiple searches (refining)
Question: Who won the 2024 Nobel Prize in Physics and what was their contribution?

Thought: I need to search for the 2024 Nobel Prize in Physics winner.
Action: tavily_search
Action Input: 2024 Nobel Prize in Physics winner
Observation: [Search results showing Anne L'Huillier, Pierre Agostini, and Ferenc Krausz won for attosecond physics]

Thought: I have the names, but I should get more details about their specific contribution.
Action: tavily_search
Action Input: attosecond physics 2024 Nobel Prize contribution
Observation: [Search results explaining their work on generating attosecond pulses of light to study electron dynamics]

Thought: I now have complete information about the winners and their contribution.
Final Answer: The 2024 Nobel Prize in Physics was awarded to Anne L'Huillier, Pierre Agostini, and Ferenc Krausz for their work on attosecond physics [1]. They developed experimental methods for generating attosecond pulses of light, which can be used to study the dynamics of electrons in matter [2].

Sources:
[1] Nobel Prize 2024 Physics - https://nobelprize.org/prizes/physics/2024
[2] Attosecond Physics Explained - https://science.org/attosecond-nobel-2024"""


# Global source tracking for current query
_current_sources = []


def build_agent():
    """Create and return a ReAct agent with custom prompt template."""
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite-preview",
        google_api_key=GEMINI_API_KEY,
        temperature=0,
    )

    checkpointer = MemorySaver()

    agent = create_agent(
        model=llm,
        tools=[tavily_search],
        system_prompt=REACT_SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )

    return agent


def _extract_text(content) -> str:
    """
    Normalize AIMessage/ToolMessage .content into a plain string.

    Gemini (via ChatGoogleGenerativeAI) can return content as a list of
    content blocks instead of a flat string -- e.g. [{"type": "text",
    "text": "..."}], sometimes alongside non-text blocks (thought/reasoning
    metadata). This flattens any shape down to plain text safely.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text") or block.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    return str(content) if content else ""


def track_sources_from_observation(observation: str):
    """Extract and track sources from a Tavily search observation."""
    global _current_sources

    lines = observation.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line and line[0].isdigit() and '. ' in line:
            title = line.split('. ', 1)[1] if '. ' in line else "Untitled"
            if i + 1 < len(lines) and 'URL:' in lines[i + 1]:
                url = lines[i + 1].split('URL:', 1)[1].strip()
                _current_sources.append((title, url))
        i += 1


def extract_final_answer(content: str) -> str:
    """Extract the final answer text from AI message content."""
    text = _extract_text(content)

    if "Final Answer:" in text:
        return text.split("Final Answer:", 1)[1].strip()

    # If no "Final Answer:" marker but content exists and no tool calls,
    # treat the entire content as the final answer
    return text.strip() if text.strip() else None


def add_sources_section(final_answer: str, tracked_sources: list) -> str:
    """Add Sources section to final answer if not already present (deterministic)."""
    if "\nSources:" in final_answer or "\n\nSources:" in final_answer:
        return final_answer  # Already present

    if not tracked_sources:
        return final_answer

    sources_text = "\n\nSources:\n"
    for i, (title, url) in enumerate(tracked_sources, 1):
        sources_text += f"[{i}] {title} - {url}\n"

    return final_answer + sources_text


def run_agent(query: str, thread_id: str = "default", stream=False):
    """
    Run the ReAct agent with a query.

    Args:
        query: User question
        thread_id: Unique conversation thread ID for memory
        stream: If True, yield intermediate steps; otherwise return final result

    Returns:
        Final answer with sources (if stream=False)
        Generator of intermediate steps (if stream=True)
    """
    global _current_sources
    _current_sources = []  # Reset sources for new query

    agent = build_agent()

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 10
    }

    try:
        result = agent.invoke(
            {"messages": [("user", query)]},
            config=config
        )

        messages = result.get("messages", [])
        final_answer = None

        for msg in messages:
            msg_type = getattr(msg, 'type', None)

            if msg_type == 'tool':
                track_sources_from_observation(_extract_text(msg.content))

            elif msg_type == 'ai':
                # Only consider AI messages with no tool call as candidates
                # for the final answer (the loop only ends this way).
                if not getattr(msg, 'tool_calls', None):
                    text = _extract_text(msg.content)
                    if text:
                        if "Final Answer:" in text:
                            final_answer = text.split("Final Answer:", 1)[1].strip()
                        else:
                            final_answer = text.strip()

        if final_answer:
            final_answer = add_sources_section(final_answer, _current_sources)
            return final_answer

        return "No answer generated."

    except GraphRecursionError:
        partial_answer = "Reached reasoning limit. Providing best answer based on available information.\n\n"
        if _current_sources:
            partial_answer = add_sources_section(partial_answer, _current_sources)
        return partial_answer
    except Exception as e:
        return f"Error running agent: {str(e)}"


def get_current_sources():
    """Return the sources tracked for the current query."""
    return _current_sources


if __name__ == "__main__":
    print("Testing ReAct Agent\n")
    print("=" * 60)

    test_query = "What is the current weather in Paris?"
    print(f"Query: {test_query}\n")

    result = run_agent(test_query, thread_id="test-session")
    print("\nFinal Answer:")
    print(result)
    print("\nSources tracked:", get_current_sources())
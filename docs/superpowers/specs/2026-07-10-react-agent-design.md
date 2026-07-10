# ReAct Agent with LangChain - Design Specification

**Date:** 2026-07-10  
**Project:** Week 2 - ReAct Agent with Web Search  
**Status:** Approved

## Overview

Build a ReAct (Reason + Act) agent using **LangChain** that answers user queries by searching the web via **Tavily** and grounding its final answer in retrieved sources with inline numbered citations. Deploy as a **Streamlit** chatbot with visible, step-by-step reasoning.

### Core Requirement: True ReAct Agent

The distinguishing trait of ReAct is that the model's reasoning is **EXPLICIT and VISIBLE** at each step. The agent must follow this structure on every turn:

```
Thought: <reasoning about what's needed next>
Action: <tool name>
Action Input: <tool arguments>
Observation: <tool result>
... (repeat Thought/Action/Observation as needed) ...
Thought: I now have enough information to answer.
Final Answer: <grounded answer with inline source citations>
```

### Tech Stack

- **Agent framework:** LangChain (built-in ReAct agent support)
- **LLM:** Gemini 3.1 Flash Lite (via OpenAI-compatible endpoint)
- **Search tool:** Tavily API
- **UI:** Streamlit with streaming callbacks to display reasoning steps
- **Package manager:** uv

## Architecture Overview

The ReAct agent uses **LangChain's built-in ReAct implementation** with three main components:

### 1. ReAct Agent Core (`react_agent.py`)

- **ChatOpenAI wrapper** pointing to Gemini 3.1 Flash Lite endpoint
- **create_agent()** from langchain.agents with customized ReAct prompt template containing few-shot examples
- **MemorySaver checkpointer** for stateful conversations keyed by thread_id
- Direct graph invocation with `recursion_limit` to prevent infinite loops

### 2. Tavily Search Tool (`tools/tavily_search.py`)

- LangChain `Tool` wrapper around Tavily API
- Returns structured results with URLs for citation tracking
- Extracts title, URL, and content snippet from each search result

### 3. Streamlit UI with Streaming (`app.py`)

- Uses LangGraph event streaming to capture intermediate steps
- Displays each Thought/Action/Observation in `st.expander` components as they happen
- Post-processes final answer to deterministically append Sources list from tracked URLs
- Maintains conversation thread_id in `st.session_state`

**Key benefit:** The ReAct loop (parsing "Thought:", "Action:", "Observation:") is already implemented and battle-tested in LangGraph. We customize the prompt template to add few-shot examples and use event streaming to display steps in real-time.

## LangGraph Components & Setup

### LLM Client

**ChatOpenAI** class configured to point to Gemini endpoint:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    model="gemini-3.1-flash-lite-preview",
    api_key=GEMINI_API_KEY,
    temperature=0  # Deterministic reasoning
)
```

### Agent Creation

**create_agent()** from langchain.agents creates the ReAct agent:

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()  # In-memory conversation state

agent = create_agent(
    model=llm,
    tools=[tavily_tool],
    system_prompt=custom_react_prompt  # Custom system prompt with few-shot examples
)
```

- Returns a compiled graph (not an agent object)
- `system_prompt` parameter accepts custom system prompt with ReAct format and few-shot examples
- Automatically follows Thought → Action → Action Input → Observation → Final Answer pattern
- Note: Checkpointer is passed via config at invocation time, not at creation time

### Agent Execution

Direct graph invocation replaces AgentExecutor:

```python
config = {
    "configurable": {
        "thread_id": session_thread_id  # Unique per conversation session
    },
    "recursion_limit": 10  # Prevents infinite loops (equivalent to max_iterations)
}

result = agent.invoke({"messages": [("user", query)]}, config=config)
```

- `thread_id` identifies the conversation session for memory persistence
- `recursion_limit` prevents infinite loops
- Returns state dict with `messages` list containing full conversation

### Conversation Memory

**MemorySaver** checkpointer handles conversation state:
- Automatically persists conversation history keyed by `thread_id`
- No need for explicit `ConversationBufferMemory` or memory injection
- Store `thread_id` in `st.session_state` across Streamlit reruns
- Each user session gets a unique thread_id (e.g., generated UUID)

## Custom ReAct Prompt Template

LangChain's default ReAct prompt will be customized to enforce the explicit Thought → Action → Observation format.

### Prompt Structure

```
You are a helpful AI assistant that answers questions by reasoning step-by-step.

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
```

### Few-Shot Examples

The prompt will include 2 examples embedded directly in the instructions:

**Example 1: Single search → answer**
```
Question: What is the current weather in Paris?

Thought: I need to search for the current weather in Paris.
Action: tavily_search
Action Input: "current weather in Paris France"
Observation: [Search results showing temperature 18°C, partly cloudy, from weather.com]

Thought: I now have the weather information for Paris.
Final Answer: The current weather in Paris is 18°C with partly cloudy skies [1].

Sources:
[1] Paris Weather - https://weather.com/weather/today/paris-france
```

**Example 2: Multiple searches (refining)**
```
Question: Who won the 2024 Nobel Prize in Physics and what was their contribution?

Thought: I need to search for the 2024 Nobel Prize in Physics winner.
Action: tavily_search
Action Input: "2024 Nobel Prize in Physics winner"
Observation: [Search results showing Anne L'Huillier, Pierre Agostini, and Ferenc Krausz won for attosecond physics]

Thought: I have the names, but I should get more details about their specific contribution.
Action: tavily_search
Action Input: "attosecond physics 2024 Nobel Prize contribution"
Observation: [Search results explaining their work on generating attosecond pulses of light to study electron dynamics]

Thought: I now have complete information about the winners and their contribution.
Final Answer: The 2024 Nobel Prize in Physics was awarded to Anne L'Huillier, Pierre Agostini, and Ferenc Krausz for their work on attosecond physics [1]. They developed experimental methods for generating attosecond pulses of light, which can be used to study the dynamics of electrons in matter [2].

Sources:
[1] Nobel Prize 2024 Physics - https://nobelprize.org/prizes/physics/2024
[2] Attosecond Physics Explained - https://science.org/attosecond-nobel-2024
```

### Enforcement Mechanisms

- The prompt explicitly states "You MUST use this exact format"
- Few-shot examples model the desired behavior
- LangGraph's agent implementation expects this format, naturally reinforcing the pattern
- Custom instructions emphasize citation requirements

## Tavily Tool Implementation

### Tool Definition

LangChain tool using `@tool` decorator:

```python
from langchain_core.tools import tool
from tavily import TavilyClient

@tool
def tavily_search(query: str) -> str:
    """Search the web for current information. Input should be a search query string."""
    client = TavilyClient(api_key=TAVILY_API_KEY)
    results = client.search(
        query=query,
        max_results=5,
        search_depth="advanced"
    )
    return format_results(results)
```

- Uses `@tool` decorator from `langchain_core.tools` instead of `Tool` class
- Docstring becomes the tool description for the agent
- Function name becomes the tool name

### API Configuration

- Uses `TAVILY_API_KEY` from `.env`
- Search parameters:
  - `max_results=5` - returns top 5 search results
  - `search_depth="advanced"` - for comprehensive results
  - Include raw content for better context

### Return Format

Structured string with:

```
1. [Title]
   URL: https://example.com/page1
   Content: [snippet]

2. [Title]
   URL: https://example.com/page2
   Content: [snippet]
...
```

### Citation Tracking

The tool tracks sources in thread-local state during execution:
- After each search, append `(title, url)` tuples to a tracked sources list
- Store this list in `st.session_state` keyed by current query/turn
- Use this list to deterministically generate the Sources section after agent completes
- Sources list is reset at the start of each new user query

## Citation System

### Source Tracking (Deterministic)

- After each `tavily_search` call, extract URLs from the tool result
- Store sources in a list: `[(title, url), (title, url), ...]`
- Maintain this list in `st.session_state` for the current query turn
- Accumulate sources across multiple searches within the same turn
- Reset the list at the start of each new user query

### Citation Injection (No LLM Inference)

**Deterministic post-processing** after the agent produces its final answer:

1. Check if the agent already included a "Sources:" section in the Final Answer
2. If yes: return the answer as-is (agent followed instructions correctly)
3. If no: programmatically append Sources section from tracked sources list

```python
def add_sources_section(final_answer: str, tracked_sources: list) -> str:
    # Check if model already added Sources
    if "\nSources:" in final_answer or "\n\nSources:" in final_answer:
        return final_answer  # Already present
    
    # Otherwise, append from tracked list (deterministic)
    sources_text = "\n\nSources:\n"
    for i, (title, url) in enumerate(tracked_sources, 1):
        sources_text += f"[{i}] {title} - {url}\n"
    
    return final_answer + sources_text
```

**Critical: No LLM calls for citation repair.** If the model's inline citations `[1], [2]` don't match the tracked sources, we do NOT attempt to "fix" the mapping with another LLM call. We simply ensure the Sources list is complete and accurate based on what Tavily actually returned.

### Final Answer Format

```
[Agent's answer with inline citations like [1] and [2]]

Sources:
[1] Title - https://example.com/page1
[2] Title - https://example.com/page2
[3] Title - https://example.com/page3
```

### Citation Accuracy

- Sources list is ALWAYS generated from tracked Tavily results, never from LLM inference
- Citation numbers map to the order sources were retrieved (chronological)
- Every source that was retrieved appears in the Sources list
- If the model misses inline citations, the Sources list is still accurate and complete

## Streamlit UI with Streaming

### Chat Interface

- Similar to week-1: chat input at bottom, message history displayed above
- User messages and final answers shown in standard chat bubbles

### Streaming Reasoning Steps

Use LangGraph event streaming to capture intermediate steps:

```python
# LangGraph uses event streaming, not callbacks
for event in agent.stream(
    {"messages": [("user", query)]},
    config={"configurable": {"thread_id": thread_id}},
    stream_mode="values"
):
    messages = event.get("messages", [])
    for msg in messages:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                # Display Action
                st.expander(f"🤔 Action: {msg.tool_calls[0]['name']}")
            else:
                # Thought or Final Answer
                st.write(msg.content)
        elif isinstance(msg, ToolMessage):
            # Display Observation
            st.expander("Observation").write(msg.content)
```

For each Thought/Action/Observation cycle:
- Extract messages from the event stream
- AIMessage with tool_calls → Action step
- AIMessage without tool_calls → Thought or Final Answer
- ToolMessage → Observation
- Create `st.expander` for each reasoning step
- Default state: expanded for current step, collapsed for previous steps

### Visual Structure Example

```
User: What's the weather in Paris?

🤔 Reasoning Step 1 (expanded)
  Thought: I need to search for current weather in Paris
  Action: tavily_search
  Action Input: "Paris weather today"
  Observation: [Tavily results]

🤔 Reasoning Step 2 (collapsed)
  Thought: I now have enough information
  
Assistant: The weather in Paris is 18°C with partly cloudy skies [1].

Sources:
[1] Paris Weather - https://weather.com/paris
```

### Implementation Approach

- Use `st.status()` or `st.expander()` for each reasoning step
- Capture intermediate steps from LangGraph's event stream
- Parse message types (AIMessage, ToolMessage) to identify Thought/Action/Observation
- Display final answer in regular chat message format with appended Sources section
- Auto-collapse previous steps when a new step begins

**Note:** LangGraph's event streaming provides full state snapshots, not individual callbacks. Extract the `messages` list from each event and process new messages incrementally to display reasoning steps in real-time.

## Conversation Memory

### Memory Implementation

**MemorySaver** checkpointer handles conversation state automatically:
- Keyed by `thread_id` in the config passed to agent invocation
- No explicit memory object or injection needed - LangGraph handles this internally
- Full message history is persisted and loaded based on thread_id

### Streamlit Integration

- Generate unique `thread_id` per session: `str(uuid.uuid4())`
- Store thread_id in `st.session_state.thread_id`
- Persist across Streamlit reruns within the same browser session
- Clear button to reset conversation (generate new thread_id)

### How It Works with ReAct

- Each query automatically gets the full chat history from the checkpointer
- Agent can reference previous searches, answers, and reasoning
- Follow-up questions like "tell me more" or "what about X instead?" work naturally
- Sources accumulate per conversation turn but reset between turns (each answer cites only its own sources)

### Memory Scope

- **Conversation history:** persistent across queries keyed by thread_id
- **Reasoning trace:** reset for each new user query (fresh Thought/Action/Observation loop)
- **Source list:** accumulated during a single query, displayed in final answer, then reset

## Error Handling

### Tavily API Failures

- Wrap Tavily calls in try/except
- If search fails: return "Search unavailable, please try again" as the observation
- Agent can then decide to retry or answer based on prior knowledge
- Display error in the reasoning trace so user sees what happened

### Model Output Parsing Errors

- LangGraph's agent handles malformed model output internally
- If the model produces invalid tool calls or doesn't follow the expected format, LangGraph will attempt recovery by prompting the model again
- No explicit `handle_parsing_errors` flag needed - error recovery is built into the graph execution
- Persistent formatting issues will eventually hit the recursion limit (see below)
- Monitor agent responses for formatting problems in the reasoning trace displayed to users

### Recursion Limit Exceeded

- `recursion_limit` in the config prevents infinite loops during graph execution
- When hit, raises `GraphRecursionError` from langgraph
- Catch this exception in app.py and display user-friendly message: "Reached reasoning limit, providing best answer based on available information"
- Extract partial results from the last valid state before the limit was hit
- Return whatever the agent has gathered so far with citations from tracked sources

### API Key Validation

- Check for required keys (GEMINI_API_KEY, TAVILY_API_KEY) on startup
- Display clear error message if missing, with instructions to add to `.env`
- Prevent app from starting with incomplete configuration

### Citation System Failures

- If post-processing can't match citations: display answer without numbered citations but still include Sources list
- Better to show an answer without perfect citations than to fail completely

## Project Structure

```
week-2/
├── .env                           # API keys (GEMINI_API_KEY, TAVILY_API_KEY)
├── .gitignore                     # Ignore .env, __pycache__, .venv
├── .python-version                # Python 3.13
├── pyproject.toml                 # Dependencies: langchain, langchain-openai, 
│                                  # tavily-python, streamlit
├── uv.lock                        # Lockfile for uv
├── README.md                      # Setup instructions, architecture diagram
├── app.py                         # Streamlit entry point with chat UI
├── config.py                      # Load environment variables
├── react_agent.py                 # ReAct agent setup: create agent, custom prompt,
│                                  # run function with streaming callbacks
└── tools/
    ├── __init__.py                # Re-exports
    └── tavily_search.py           # Tavily search tool wrapper for LangChain
```

### Key Files

- **react_agent.py** - Creates the ReAct agent with custom prompt template and few-shot examples using langchain.agents.create_agent with checkpointer for conversation memory
- **tools/tavily_search.py** - LangChain Tool wrapper for Tavily API
- **app.py** - Streamlit UI that captures intermediate steps via LangGraph event streaming and displays them in expanders
- **config.py** - Loads API keys from `.env` (same pattern as week-1)

### Dependencies

```toml
dependencies = [
    "langchain>=0.3.0",
    "langchain-core>=0.3.0",
    "langchain-openai>=0.2.0",
    "tavily-python>=0.5.0",
    "streamlit>=1.39.0"
]
```

## Key Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Agent framework | LangGraph | Modern ReAct implementation with built-in checkpointing, replaces deprecated LangChain agent APIs |
| Model | Gemini 3.1 Flash Lite | Fast, cost-effective, reliable function calling (same as week-1 for consistency) |
| LLM Client | ChatOpenAI pointed at Gemini endpoint | LangChain's OpenAI integration works with OpenAI-compatible endpoints |
| ReAct implementation | langchain.agents.create_agent() | Native ReAct pattern with system_prompt for custom prompts, modern API replacing deprecated implementations |
| UI streaming | LangGraph event streaming | Captures intermediate agent steps (Thought/Action/Observation) via event stream for real-time display |
| Citation format | Inline numbered [1], [2] with Sources list | Clear, unambiguous mapping from claims to sources, easy to verify |
| Citation injection | Deterministic (no LLM repair) | Track sources as retrieved, append programmatically - prevents incorrect claim-to-source mappings |
| Memory | MemorySaver checkpointer | Built-in conversation persistence keyed by thread_id, replaces deprecated ConversationBufferMemory |
| Search depth | Tavily "advanced" mode with 5 results | Balances comprehensive results with response time and cost |
| Package manager | uv | Fast, modern Python package management with lockfile (consistent with week-1) |

## Success Criteria

1. **Explicit reasoning visible:** Every response shows Thought → Action → Observation loop in expandable UI elements
2. **Citations present:** Final answers include inline numbered citations [1], [2] with complete Sources list
3. **Conversational:** Users can ask follow-up questions that reference prior context
4. **Error resilience:** Graceful handling of API failures, parsing errors, and iteration limits
5. **Consistent with week-1:** Similar Streamlit UI, same model endpoint, familiar project structure

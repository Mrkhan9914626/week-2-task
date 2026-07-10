import streamlit as st
import uuid
from react_agent import build_agent, get_current_sources, _current_sources
from react_agent import track_sources_from_observation, add_sources_section, extract_final_answer

st.set_page_config(
    page_title="ReAct Agent with Web Search",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 ReAct Agent with Web Search")
st.caption("Powered by Gemini 3.1 Flash Lite + Tavily Search")

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar with controls
with st.sidebar:
    st.header("Controls")
    if st.button("Clear Conversation", type="primary"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"Thread ID: {st.session_state.thread_id[:8]}...")

    st.divider()
    st.subheader("About")
    st.markdown("""
    This is a ReAct (Reason + Act) agent that:
    - Thinks step-by-step before acting
    - Searches the web for current information
    - Cites sources in its answers

    Watch the reasoning steps unfold in real-time!
    """)

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run agent with streaming
    with st.chat_message("assistant"):
        # Create container for reasoning steps
        reasoning_container = st.container()

        # Create container for final answer
        answer_container = st.container()

        with reasoning_container:
            st.caption("💭 Reasoning Steps")

            # Create agent and config
            agent = build_agent()
            config = {
                "configurable": {
                    "thread_id": st.session_state.thread_id
                },
                "recursion_limit": 10
            }

            # Track reasoning steps and sources
            step_number = 0
            processed_message_count = 0
            final_answer_text = None

            # Stream agent execution
            try:
                for event in agent.stream(
                    {"messages": [("user", prompt)]},
                    config=config,
                    stream_mode="values"
                ):
                    messages = event.get("messages", [])

                    # Only process NEW messages (skip already processed ones)
                    new_messages = messages[processed_message_count:]
                    processed_message_count = len(messages)

                    # Process new messages
                    for msg in new_messages:
                        msg_type = getattr(msg, 'type', None)

                        if msg_type == 'ai':
                            # Check if this is a tool call (Action)
                            tool_calls = getattr(msg, 'tool_calls', None)
                            if tool_calls:
                                for tool_call in tool_calls:
                                    tool_name = tool_call.get('name', 'unknown')
                                    tool_input = tool_call.get('args', {})

                                    step_number += 1
                                    with st.expander(f"🔧 Step {step_number}: Action - {tool_name}", expanded=True):
                                        st.write(f"**Input:** {tool_input}")

                            # Check if this is a final answer (no tool calls)
                            elif msg.content:
                                extracted = extract_final_answer(msg.content)
                                if extracted:
                                    final_answer_text = extracted

                        elif msg_type == 'tool':
                            # Tool observation
                            with st.expander(f"📊 Observation", expanded=False):
                                st.text(msg.content[:500] + "..." if len(msg.content) > 500 else msg.content)

                            # Track sources from this observation
                            track_sources_from_observation(msg.content)

            except Exception as e:
                st.error(f"Error running agent: {str(e)}")
                final_answer_text = "I encountered an error while processing your request."

        # Display final answer
        with answer_container:
            st.divider()

            if final_answer_text:
                # Get tracked sources from the module
                from react_agent import _current_sources

                # Add sources section if needed
                final_answer_with_sources = add_sources_section(
                    final_answer_text,
                    _current_sources
                )

                st.markdown(final_answer_with_sources)

                # Save to chat history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_answer_with_sources
                })
            else:
                st.warning("No final answer was generated.")

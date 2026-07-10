# ReAct Agent with Web Search

A ReAct (Reason + Act) agent powered by Google Gemini 3.1 Flash Lite and Tavily Search, with a Streamlit interface for real-time reasoning visualization.

**🌐 Live Demo:** https://week-2-task-iiahfzozvjypjguuzyaqpk.streamlit.app/

## Features

- **Step-by-step reasoning**: Watch the agent think through problems in real-time
- **Web search integration**: Finds current information using Tavily Search API
- **Source citations**: Answers include inline citations and complete source lists
- **Conversation memory**: Maintains context across multiple queries in a session

## Tech Stack

- **LLM**: Google Gemini 3.1 Flash Lite via LangChain
- **Search**: Tavily Search API
- **Framework**: LangChain + LangGraph for agent orchestration
- **UI**: Streamlit with streaming support
- **Python**: 3.13+

## Local Development

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- API keys for:
  - [Google AI Studio](https://makersuite.google.com/app/apikey) (Gemini)
  - [Tavily](https://tavily.com/) (Search)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/Mrkhan9914626/week-2-task.git
cd week-2-task
```

2. Install dependencies:
```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

3. Create a `.env` file with your API keys:
```bash
GEMINI_API_KEY=your-gemini-api-key
TAVILY_API_KEY=your-tavily-api-key
```

4. Run the app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Deploy to Streamlit Cloud

### Quick Deploy

1. Fork this repository to your GitHub account

2. Go to [share.streamlit.io](https://share.streamlit.io)

3. Click "New app" and select your forked repository

4. Set the main file path to `app.py`

5. Click "Advanced settings" and add your secrets:
```toml
GEMINI_API_KEY = "your-gemini-api-key"
TAVILY_API_KEY = "your-tavily-api-key"
```

6. Click "Deploy"

### Detailed Steps

1. **Get API Keys**:
   - Gemini: Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Tavily: Sign up at [tavily.com](https://tavily.com/)

2. **Configure Secrets**:
   - In Streamlit Cloud, go to your app settings
   - Navigate to "Secrets" section
   - Paste your keys in TOML format (see `.streamlit/secrets.toml.example`)

3. **Deploy**:
   - Streamlit Cloud will automatically detect `requirements.txt`
   - The app will build and deploy in a few minutes

## Project Structure

```
.
├── app.py                 # Streamlit UI
├── react_agent.py         # Core ReAct agent implementation
├── config.py              # Configuration and API key loading
├── tools/
│   ├── __init__.py
│   └── tavily_search.py   # Tavily search tool wrapper
├── docs/
│   └── superpowers/
│       └── specs/
│           └── 2026-07-10-react-agent-design.md  # Design specification
├── requirements.txt       # Python dependencies
└── .streamlit/
    └── secrets.toml.example  # Example secrets configuration
```

## Usage

1. Enter your question in the chat input
2. Watch the agent's reasoning process unfold step-by-step
3. View the final answer with inline source citations
4. Click "Clear Conversation" in the sidebar to start fresh

## Example Queries

- "What is the current weather in Paris?"
- "Who won the 2024 Nobel Prize in Physics and what was their contribution?"
- "What are the latest developments in AI safety?"

## License

MIT

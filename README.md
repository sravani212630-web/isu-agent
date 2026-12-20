# isu-agent

A collection of AI agents built with CrewAI, a local Ollama model (qwen2.5:7b) and a Streamlit UI.

## Agents
- Simple Agent: ask a question, get a researched answer
- Instagram Copywriter: web research, caption, image prompt and image
- Sequential Tasks Agents: Researcher, Analyst and Writer pipeline
- Travel Planning Agents: local expert, logistics planner and concierge build a day-by-day itinerary
- Multi Agent Flow: Innovator, Analyst and Product Manager turn a market into a product brief
- Content Aggregator: searches recent news, summarizes each article, and writes a digest with sources
- Price Deal Finder: searches listings and coupon news, calculates the best price, and gives buying advice
## Project structure
- `app.py` - Streamlit UI
- `registry.py` - list of all agents and their input forms
- `common.py` - shared model, web search and image helpers
- `main.py` - terminal menu
- `agents/` - one file per agent

## Setup
1. Install Python, Git and Ollama, then run `ollama pull qwen2.5:7b`
2. `python -m venv venv`, then `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. Start Ollama (`ollama serve`) if it isn't already running
5. Run the UI: `streamlit run app.py` (or the terminal menu: `python main.py`)

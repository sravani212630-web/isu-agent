import urllib.parse

import requests
from crewai import LLM
from crewai.tools import tool
from ddgs import DDGS


def get_llm() -> LLM:
    """The AI model used by every agent (runs locally through Ollama)."""
    return LLM(
        model="ollama/qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0.7,
    )


def search_web(query: str) -> str:
    """Plain function: search DuckDuckGo and return titles, snippets and links."""
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return "No search results found."
    return "\n\n".join(f"{r['title']}\n{r['body']}\n{r['href']}" for r in results)


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo) and return titles, snippets and links."""
    return search_web(query)


def generate_image(prompt: str, filename: str = "output.png") -> str:
    """Send a text prompt to a free image service and save the picture."""
    url = (
        "https://image.pollinations.ai/prompt/"
        + urllib.parse.quote(prompt)
        + "?width=1024&height=1024&nologo=true"
    )
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    with open(filename, "wb") as f:
        f.write(r.content)
    return filename

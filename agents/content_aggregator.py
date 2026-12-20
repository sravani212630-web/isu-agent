from html.parser import HTMLParser

import requests
from crewai import Agent, Task, Crew, Process
from ddgs import DDGS

from common import get_llm

TIME_CODES = {"Past day": "d", "Past week": "w", "Past month": "m"}

STYLE_GUIDE = {
    "Bullet digest": (
        "Format: a one-sentence overview, then 5-8 bullet points of the key "
        "developments, then a short 'What to watch' line."
    ),
    "Newsletter": (
        "Format: a catchy title, a friendly 2-sentence intro, 3-4 short sections "
        "with subheadings grouping related stories, and a one-line sign-off."
    ),
    "Executive brief": (
        "Format: 'Bottom line' (2 sentences), 'Key developments' (4-6 bullets), "
        "'Risks and open questions' (2-3 bullets). Keep it concise and neutral."
    ),
}


class _ParagraphParser(HTMLParser):
    """Collects the text inside <p> tags and ignores scripts and styles."""

    def __init__(self):
        super().__init__()
        self.in_p = False
        self.skip = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.skip += 1
        if tag == "p":
            self.in_p = True

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self.skip:
            self.skip -= 1
        if tag == "p":
            self.in_p = False

    def handle_data(self, data):
        if self.in_p and not self.skip:
            text = data.strip()
            if text:
                self.parts.append(text)


def _fetch_text(url: str, limit: int = 2500) -> str:
    """Download an article page and return its first paragraphs (or '')."""
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        parser = _ParagraphParser()
        parser.feed(r.text)
        return " ".join(parser.parts)[:limit]
    except Exception:
        return ""


def _search_news(topic: str, timelimit: str, want: int) -> list:
    """Search DuckDuckGo News and return up to `want` unique articles."""
    try:
        results = DDGS().news(topic, timelimit=timelimit, max_results=want * 2)
    except Exception as e:
        print(f"News search failed: {e}")
        return []

    articles, seen = [], set()
    for r in results or []:
        url = r.get("url") or r.get("href") or ""
        title = (r.get("title") or "").strip()
        if not url or not title or url in seen:
            continue
        seen.add(url)
        articles.append({
            "title": title,
            "source": r.get("source") or "",
            "date": (r.get("date") or "")[:10],
            "url": url,
            "snippet": (r.get("body") or "").strip(),
        })
        if len(articles) >= want:
            break
    return articles


def _summarize(llm, topic: str, item: dict, text: str) -> str:
    """One batch item: summarize a single article."""
    prompt = (
        f"Summarize this news article about '{topic}' in 2-3 factual sentences. "
        "Use ONLY the text below. If the text is short, summarize just what it "
        "says. Do not add outside facts.\n\n"
        f"Title: {item['title']}\nSource: {item['source']}\n\nText:\n{text}"
    )
    try:
        return str(llm.call(prompt)).strip()
    except Exception as e:
        return item["snippet"] or f"(Could not summarize: {e})"


def run(
    topic: str,
    timeframe: str = "Past week",
    articles: int = 5,
    style: str = "Bullet digest",
    depth: str = "Fast: headlines and snippets",
) -> dict:
    n = int(articles)
    read_full = depth.startswith("Slower")

    # ---------- Step 1: web search (news) ----------
    print("Searching the news...")
    items = _search_news(topic, TIME_CODES.get(timeframe, "w"), n)
    if not items:
        return {
            "final": f"No recent news found for **{topic}** ({timeframe.lower()}). "
                     "Try a broader topic or a longer time range.",
            "steps": [],
        }

    llm = get_llm()

    # ---------- Step 2: batch run (summarize each article) ----------
    for i, item in enumerate(items, start=1):
        print(f"Summarizing article {i} of {len(items)}...")
        text = _fetch_text(item["url"]) if read_full else ""
        if len(text) < 300:               # page blocked or too short: use snippet
            text = item["snippet"]
        item["summary"] = _summarize(llm, topic, item, text)

    # ---------- Step 3: News Editor agent writes the digest ----------
    numbered = "\n\n".join(
        f"[{i}] {it['title']} ({it['source']}, {it['date']})\n{it['summary']}"
        for i, it in enumerate(items, start=1)
    )

    editor = Agent(
        role="News Editor",
        goal="Turn article summaries into a clear, accurate digest",
        backstory="A careful news editor who only reports what the sources say, "
                  "groups related stories and cites every claim by number.",
        llm=llm,
        verbose=True,
        max_iter=5,
    )

    digest_task = Task(
        description=(
            f"Topic: {topic}\nTime range: {timeframe}\n\n"
            f"Article summaries:\n{numbered}\n\n"
            f"Write a {style} on this topic using ONLY these summaries.\n"
            f"{STYLE_GUIDE.get(style, STYLE_GUIDE['Bullet digest'])}\n"
            "Cite sources by their numbers like [1], [2]. Do not invent facts, "
            "quotes or numbers. Output Markdown only."
        ),
        expected_output=f"A {style} in Markdown with numbered citations.",
        agent=editor,
    )

    crew = Crew(agents=[editor], tasks=[digest_task], process=Process.sequential)
    digest = crew.kickoff().raw

    # ---------- Added by code, so the links are always real ----------
    sources = "\n".join(
        f"{i}. [{it['title']}]({it['url']})"
        + (f" - {it['source']}" if it["source"] else "")
        + (f", {it['date']}" if it["date"] else "")
        for i, it in enumerate(items, start=1)
    )
    final = (
        f"{digest}\n\n## Sources\n{sources}\n\n---\n"
        "*Summaries are AI-generated from news results. Open the links to read "
        "the original articles.*"
    )

    steps = [
        (
            "\U0001F4F0 Step 1: Articles found",
            "\n".join(
                f"{i}. **{it['title']}** - {it['source']} {it['date']}"
                for i, it in enumerate(items, start=1)
            ),
        ),
        (
            "\U0001F4DD Step 2: Article summaries",
            "\n\n".join(
                f"**[{i}] {it['title']}**  \n{it['summary']}"
                for i, it in enumerate(items, start=1)
            ),
        ),
    ]
    return {"final": final, "steps": steps}
from crewai import Agent, Task, Crew, Process
from common import get_llm, search_web


def _research(query: str, limit: int = 1800) -> str:
    """Search the web and keep the text short so the small model can cope."""
    text = search_web(query)
    if len(text) > limit:
        text = text[:limit].rsplit("\n\n", 1)[0]
    return text


def _links(*texts: str) -> list:
    seen = []
    for t in texts:
        for line in t.splitlines():
            line = line.strip()
            if line.startswith("http") and line not in seen:
                seen.append(line)
    return seen[:6]


def run(
    market: str,
    target_customer: str = "",
    product_type: str = "Any",
    constraints: str = "",
) -> dict:
    llm = get_llm()

    brief = f"Market or industry: {market}\n"
    if target_customer:
        brief += f"Target customer: {target_customer}\n"
    brief += f"Product type: {product_type}\n"
    if constraints:
        brief += f"Constraints: {constraints}\n"

    # The searches ALWAYS happen here, so the model can't skip them.
    print("Searching the web...")
    trends = _research(f"{market} market trends unmet needs customer problems")
    competitors = _research(f"{market} existing products competitors alternatives")

    # ---------- Agents ----------
    innovator = Agent(
        role="Product Innovator",
        goal="Come up with fresh, realistic product ideas for a market",
        backstory="A creative product thinker who spots unmet customer needs and "
                  "turns them into concrete, buildable ideas.",
        llm=llm, verbose=True, max_iter=5,
    )
    analyst = Agent(
        role="Market Analyst",
        goal="Evaluate ideas honestly and pick the strongest one",
        backstory="A sceptical analyst who scores ideas on demand, competition "
                  "and feasibility, and is not afraid to point out risks.",
        llm=llm, verbose=True, max_iter=5,
    )
    product_manager = Agent(
        role="Product Manager",
        goal="Turn the chosen idea into a clear, actionable product brief",
        backstory="An experienced product manager who writes focused briefs with "
                  "a small MVP, clear metrics and a realistic roadmap.",
        llm=llm, verbose=True, max_iter=5,
    )

    # ---------- Tasks ----------
    ideas_task = Task(
        description=(
            f"{brief}\n"
            f"Web research (trends and needs):\n{trends}\n\n"
            "Propose exactly 3 distinct product ideas for this market. For each "
            "give: a name, a one-line pitch, the customer problem it solves, and "
            "why now. Base them on the research above. Do not invent statistics."
        ),
        expected_output="Three product ideas, each with name, pitch, problem and why now.",
        agent=innovator,
    )

    analysis_task = Task(
        description=(
            f"{brief}\n"
            f"Web research (existing competitors):\n{competitors}\n\n"
            "Evaluate the 3 ideas from the Innovator. For each idea give scores "
            "from 1 to 10 for demand, competition (10 = little competition) and "
            "feasibility, plus the total. Mention likely competitors from the "
            "research. Then pick ONE winning idea, explain why in 3 sentences, and "
            "list its top 3 risks. Do not invent statistics."
        ),
        expected_output="Scored table of the 3 ideas, one winner, reasons and top 3 risks.",
        agent=analyst,
        context=[ideas_task],
    )

    pm_task = Task(
        description=(
            f"{brief}\n"
            "Using the Analyst's winning idea, write a product brief in Markdown "
            "with exactly this structure:\n"
            "# Product Brief: <product name>\n"
            "## One-Line Pitch\n"
            "## Problem\n"
            "## Target Users\n"
            "## Value Proposition\n"
            "## MVP Features (split into Must-have and Later)\n"
            "## Success Metrics (3-5 measurable metrics)\n"
            "## 30-60-90 Day Roadmap\n"
            "## Risks and How to Reduce Them\n"
            "## Next Steps (3 concrete actions)\n"
            "Respect the constraints. Do not invent statistics or prices."
        ),
        expected_output="A complete product brief in Markdown.",
        agent=product_manager,
        context=[ideas_task, analysis_task],
    )

    crew = Crew(
        agents=[innovator, analyst, product_manager],
        tasks=[ideas_task, analysis_task, pm_task],
        process=Process.sequential,
    )
    result = crew.kickoff()

    # The final brief, plus sources and a reminder added by code
    final = result.raw
    sources = _links(trends, competitors)
    if sources:
        final += "\n\n## Sources\n" + "\n".join(f"- {s}" for s in sources)
    final += (
        "\n\n---\n*These ideas are AI-generated starting points. "
        "Validate them with real customer research before building.*"
    )

    # Each agent's own output, so the UI can show the whole flow
    outputs = [getattr(t, "raw", str(t)) for t in getattr(result, "tasks_output", [])]
    steps = []
    if len(outputs) >= 2:
        steps = [
            ("💡 Step 1: Innovator (product ideas)", outputs[0]),
            ("📊 Step 2: Analyst (evaluation)", outputs[1]),
        ]

    return {"final": final, "steps": steps}
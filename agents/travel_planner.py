from crewai import Agent, Task, Crew, Process
from common import get_llm, search_web


def _research(query: str, limit: int = 1800) -> str:
    """Search the web and keep the text short so the small model can cope."""
    text = search_web(query)
    if len(text) > limit:
        text = text[:limit].rsplit("\n\n", 1)[0]   # cut at a result boundary
    return text


def _links(*texts: str) -> list:
    """Collect unique source links from the research text."""
    seen = []
    for t in texts:
        for line in t.splitlines():
            line = line.strip()
            if line.startswith("http") and line not in seen:
                seen.append(line)
    return seen[:6]


def run(
    destination: str,
    origin: str = "",
    days: int = 3,
    month: str = "Any",
    budget: str = "Mid-range",
    travelers: str = "Couple",
    interests=None,
) -> str:
    llm = get_llm()
    days = int(days)
    interests_text = ", ".join(interests) if interests else "sightseeing, food and local culture"
    when = f" in {month}" if month != "Any" else ""
    from_line = f"Travelling from: {origin}\n" if origin else ""

    trip_brief = (
        f"Destination: {destination}\n"
        f"{from_line}"
        f"Trip length: {days} days\n"
        f"Travel period: {month}\n"
        f"Budget level: {budget}\n"
        f"Travellers: {travelers}\n"
        f"Interests: {interests_text}"
    )

    # The searches ALWAYS happen here, so the model can't skip them.
    print("Searching the web...")
    attractions = _research(f"best things to do in {destination} {interests_text}")
    food = _research(f"{destination} local food where to eat travel tips")
    logistics = _research(
        f"{destination} how to get around cost per day {budget} travel{when}"
    )

    # ---------- Agents ----------
    local_expert = Agent(
        role="Local Expert",
        goal=f"Recommend the best places and experiences in {destination}",
        backstory="A well-travelled local guide who knows the best sights, food "
                  "and etiquette, and never invents places.",
        llm=llm, verbose=True, max_iter=5,
    )
    logistics_planner = Agent(
        role="Logistics and Budget Planner",
        goal="Work out where to stay, how to get around and what it costs",
        backstory="A practical planner who gives realistic, clearly approximate "
                  "cost estimates.",
        llm=llm, verbose=True, max_iter=5,
    )
    concierge = Agent(
        role="Travel Concierge",
        goal="Combine everything into a clear day-by-day itinerary",
        backstory="A senior travel concierge who builds relaxed, well-ordered "
                  "itineraries that avoid backtracking.",
        llm=llm, verbose=True, max_iter=5,
    )

    # ---------- Tasks ----------
    local_task = Task(
        description=(
            f"{trip_brief}\n\n"
            f"Web research (attractions):\n{attractions}\n\n"
            f"Web research (food):\n{food}\n\n"
            "List the 8-12 best places or experiences for these travellers, grouped "
            "by area, with one line on why each fits their interests. Add 3-5 local "
            "food suggestions and 3 etiquette or safety tips. Use only places from "
            "the research or very well-known landmarks. Never invent opening hours "
            "or prices."
        ),
        expected_output="Grouped list of places, food suggestions and tips.",
        agent=local_expert,
    )

    logistics_task = Task(
        description=(
            f"{trip_brief}\n\n"
            f"Web research (transport, costs):\n{logistics}\n\n"
            "Provide: (1) the best areas to stay for this budget, with the type of "
            "stay (do not invent hotel names), (2) how to get around, (3) an "
            "APPROXIMATE daily cost split into stay, food, transport and "
            "activities, in the local currency, (4) a weather or best-time note "
            "for the travel period, (5) 3 money-saving tips. Label all costs as "
            "approximate."
        ),
        expected_output="Stay areas, transport, approximate daily budget, weather, tips.",
        agent=logistics_planner,
    )

    itinerary_task = Task(
        description=(
            f"{trip_brief}\n\n"
            "Using the Local Expert and Logistics Planner outputs, write the final "
            "travel plan in Markdown with exactly this structure:\n"
            f"# {days}-Day Trip to {destination}\n"
            "## Overview (2-3 sentences)\n"
            f"## Day-by-Day Itinerary (write exactly {days} days)\n"
            "### Day 1: <theme>\n"
            "- **Morning:** ...\n- **Afternoon:** ...\n- **Evening:** ...\n"
            "(repeat for every day, grouping nearby places on the same day)\n"
            "## Where to Stay\n## Getting Around\n## Estimated Daily Budget\n"
            "## Practical Tips\n"
            "Do not invent prices, hotel names or opening hours."
        ),
        expected_output=f"A complete {days}-day itinerary in Markdown.",
        agent=concierge,
        context=[local_task, logistics_task],
    )

    crew = Crew(
        agents=[local_expert, logistics_planner, concierge],
        tasks=[local_task, logistics_task, itinerary_task],
        process=Process.sequential,
    )
    plan = crew.kickoff().raw

    # Added by code, not by the model, so it is always present
    sources = _links(attractions, food, logistics)
    if sources:
        plan += "\n\n## Sources\n" + "\n".join(f"- {s}" for s in sources)
    plan += "\n\n---\n*Prices, opening hours and availability change. Please verify before booking.*"
    return plan
import math

from crewai import Agent, Task, Crew, Process
from common import get_llm, search_web

SYMBOLS = {"INR": "\u20b9", "USD": "$", "GBP": "\u00a3", "EUR": "\u20ac"}


def _num(text):
    """Turn text like '2.50' into a number, or None if it is not a number."""
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return None


def _money(sym: str, value: float) -> str:
    return f"{sym}{value:,.2f}" if abs(value) < 1000 else f"{sym}{value:,.0f}"


def _friendly(price: float) -> float:
    """Round UP to a customer-friendly price point, never below the calculated one."""
    if price < 100:
        candidate = math.ceil(price) - 0.01
        if candidate < price:
            candidate = math.ceil(price) + 0.99
        return max(candidate, 0.99)
    return math.ceil((price + 1) / 10) * 10 - 1


def _research(query: str, limit: int = 1800) -> str:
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
    return seen[:5]


def run(
    product_name: str = "",
    category: str = "",
    currency: str = "USD",
    subscribers: int = 200,
    fixed_costs: int = 5000,
    variable_cost: str = "2.00",
    payment_fee: str = "2.9",
    margin: int = 60,
    market_check: str = "No",
) -> dict:
    sym = SYMBOLS.get(currency, "$")
    N = max(1, int(subscribers))
    F = float(fixed_costs)
    v = _num(variable_cost)
    fee_pct = _num(payment_fee)
    m_pct = float(margin)

    if v is None or fee_pct is None or v < 0 or fee_pct < 0:
        return {
            "final": "Please enter valid, non-negative numbers for the variable cost "
                     "and the payment fee (for example 2.50 and 2.9).",
            "steps": [],
        }

    f = fee_pct / 100
    m = m_pct / 100
    denom = 1 - f - m
    if denom <= 0.01:
        return {
            "final": f"A {m_pct:.0f}% margin plus a {fee_pct:.1f}% payment fee leaves "
                     "no room for costs. Please lower the target margin.",
            "steps": [],
        }

    name = product_name.strip() or "your SaaS product"

    # ---------- All the maths, done in code ----------
    fixed_per_sub = F / N
    cost_per_sub = fixed_per_sub + v
    price = cost_per_sub / denom
    rec = _friendly(price)

    revenue = rec * N
    fees = f * revenue
    variable_total = v * N
    total_costs = F + variable_total + fees
    profit = revenue - total_costs
    actual_margin = profit / revenue * 100
    contribution = rec * (1 - f) - v
    breakeven = math.ceil(F / contribution) if contribution > 0 else None
    annual = rec * 10    # annual plan with 2 months free

    walkthrough = "\n".join([
        f"1. Fixed cost per subscriber = {_money(sym, F)} / {N:,} = {_money(sym, fixed_per_sub)}",
        f"2. Variable cost per subscriber = {_money(sym, v)}",
        f"3. Total cost per subscriber = {_money(sym, cost_per_sub)}",
        f"4. Price = cost / (1 - fee - margin) = {_money(sym, cost_per_sub)} / "
        f"(1 - {f:.3f} - {m:.2f}) = **{_money(sym, price)}**",
        f"5. Rounded up to a friendly price point: **{_money(sym, rec)}**",
    ])

    # What-if: different subscriber counts
    counts = []
    for factor in (0.5, 0.75, 1, 1.5, 2):
        n = max(1, round(N * factor))
        if n not in counts:
            counts.append(n)
    sub_rows = "\n".join(
        f"| {n:,}{' (your estimate)' if n == N else ''} "
        f"| {_money(sym, (F / n + v) / denom)} "
        f"| {_money(sym, n * contribution - F)} |"
        for n in counts
    )
    sub_table = (
        f"| Subscribers | Price needed for {m_pct:.0f}% margin | "
        f"Monthly profit at {_money(sym, rec)} |\n|---|---|---|\n{sub_rows}"
    )

    # What-if: different target margins
    margin_rows = []
    for mm in sorted({30, 40, 50, 60, 70, 80, round(m_pct)}):
        d = 1 - f - mm / 100
        if d <= 0.01:
            continue
        p = cost_per_sub / d
        tag = " (your target)" if mm == round(m_pct) else ""
        margin_rows.append(
            f"| {mm}%{tag} | {_money(sym, p)} | {_money(sym, p * N * mm / 100)} |"
        )
    margin_table = (
        f"| Target margin | Price needed | Monthly profit at {N:,} subscribers |\n"
        "|---|---|---|\n" + "\n".join(margin_rows)
    )

    # ---------- Optional market research ----------
    market_text, links = "", []
    if market_check == "Yes":
        print("Checking market pricing...")
        topic = category.strip() or product_name.strip() or "SaaS"
        market_text = _research(f"{topic} software pricing plans per month")
        links = _links(market_text)

    # ---------- The Pricing Strategist agent explains the numbers ----------
    llm = get_llm()
    strategist = Agent(
        role="Pricing Strategist",
        goal="Explain the calculated price and advise on how to package it",
        backstory="A SaaS pricing consultant who explains numbers simply and never "
                  "invents prices, competitors or statistics.",
        llm=llm, verbose=True, max_iter=5,
    )

    be_text = f"{breakeven:,} subscribers" if breakeven else "not reachable at this price"
    task = Task(
        description=(
            f"Product: {name}\nCategory: {category.strip() or 'not given'}\n\n"
            "Calculated results (already computed, do NOT recalculate or change them):\n"
            f"- Subscribers estimate: {N:,}\n"
            f"- Fixed monthly costs: {_money(sym, F)}\n"
            f"- Variable cost per subscriber: {_money(sym, v)}\n"
            f"- Target margin: {m_pct:.0f}%, payment fee: {fee_pct:.1f}%\n"
            f"- Calculated price: {_money(sym, price)}; recommended price: {_money(sym, rec)}\n"
            f"- Actual margin at the recommended price: {actual_margin:.1f}%\n"
            f"- Monthly profit: {_money(sym, profit)}; break-even: {be_text}\n"
            f"- Price needed if only {counts[0]:,} subscribers sign up: "
            f"{_money(sym, (F / counts[0] + v) / denom)}\n\n"
            f"Market research (may be empty):\n{market_text or 'None'}\n\n"
            "Write in Markdown with exactly these sections:\n"
            "## Recommendation (2-3 sentences using the numbers above)\n"
            "## Why This Price Works (3 bullets about cost per subscriber, margin "
            "and break-even)\n"
            "## Packaging Ideas (suggest 3 plan names and what differentiates them, "
            f"with {_money(sym, rec)} as the middle plan; do NOT invent other prices, "
            "say 'lower' or 'higher')\n"
            "## Risks and Next Steps (3 bullets: churn, discounting, validating with "
            "real customers)\n"
            "Mention market pricing only if it appears in the research above. "
            "Never invent competitors, prices or statistics."
        ),
        expected_output="Four short Markdown sections with advice based on the numbers.",
        agent=strategist,
    )
    crew = Crew(agents=[strategist], tasks=[task], process=Process.sequential)
    advice = crew.kickoff().raw

    # ---------- Final report (numbers come from code, advice from the agent) ----------
    inputs_table = (
        "| Input | Value |\n|---|---|\n"
        f"| Expected subscribers | {N:,} |\n"
        f"| Fixed monthly costs | {_money(sym, F)} |\n"
        f"| Variable cost per subscriber | {_money(sym, v)} |\n"
        f"| Payment processing fee | {fee_pct:.1f}% |\n"
        f"| Target profit margin | {m_pct:.0f}% |"
    )
    results_table = (
        f"| Result at {_money(sym, rec)} per month | Value |\n|---|---|\n"
        f"| Monthly revenue | {_money(sym, revenue)} |\n"
        f"| Monthly costs (fixed + variable + fees) | {_money(sym, total_costs)} |\n"
        f"| Monthly profit | {_money(sym, profit)} |\n"
        f"| Actual profit margin | {actual_margin:.1f}% |\n"
        f"| Break-even subscribers | {be_text} |\n"
        f"| Annual plan (2 months free) | about {_money(sym, annual)} per year |"
    )

    sources_block = ""
    if links:
        sources_block = "\n\n## Market Research Sources\n" + "\n".join(f"- {u}" for u in links)

    final = (
        f"# SaaS Pricing: {name}\n\n"
        f"## Recommended Monthly Price: {_money(sym, rec)}\n"
        f"*Calculated exactly at {_money(sym, price)}, rounded up to a friendly price point.*\n\n"
        f"## Your Inputs\n{inputs_table}\n\n"
        f"## Results\n{results_table}\n\n"
        f"## What If You Get Fewer or More Subscribers?\n{sub_table}\n\n"
        f"## What If You Change the Target Margin?\n{margin_table}\n\n"
        f"{advice}{sources_block}\n\n---\n"
        "*This is a cost-based starting price. Real pricing also depends on what "
        "customers will pay, competitors and your positioning, so test it with "
        "real customers.*"
    )

    steps = [
        ("\U0001F9EE Step 1: The calculation (done in code)", walkthrough),
        (
            "\U0001F310 Step 2: Market research",
            "\n".join(f"- {u}" for u in links) if links
            else ("No pricing pages found." if market_check == "Yes" else "Skipped (market check is off)."),
        ),
    ]
    return {"final": final, "steps": steps}
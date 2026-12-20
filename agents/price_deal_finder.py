import re
import statistics
from urllib.parse import urlparse

import requests
from crewai import Agent, Task, Crew, Process
from ddgs import DDGS

from common import get_llm

# Currency symbols and codes we recognise (written as escapes to stay safe)
SYMBOLS = {
    "\u20b9": "\u20b9", "rs": "\u20b9", "rs.": "\u20b9", "inr": "\u20b9",
    "$": "$", "usd": "$", "cad": "CA$", "aud": "A$",
    "\u00a3": "\u00a3", "gbp": "\u00a3",
    "\u20ac": "\u20ac", "eur": "\u20ac",
}
CODES = {
    "INR": "\u20b9", "USD": "$", "GBP": "\u00a3", "EUR": "\u20ac",
    "CAD": "CA$", "AUD": "A$",
}

PRICE_RE = re.compile(
    r"(\u20b9|Rs\.?|INR|USD|CAD|AUD|GBP|EUR|\$|\u00a3|\u20ac)\s?"
    r"(\d+(?:,\d{2,3})*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
# Remove EMI and "per month" amounts so they are not mistaken for prices
EMI_RE = re.compile(r"(?i)\bemi\b[^.\n]{0,80}")
PER_MONTH_RE = re.compile(
    r"(?i)(?:\u20b9|rs\.?|inr|usd|\$|\u00a3|\u20ac)\s?\d[\d,.]*\s*(?:/|per\s)\s*(?:month|mo)\b"
)


def _prices_in(text: str) -> list:
    """Find (currency, amount) pairs in a piece of text."""
    text = EMI_RE.sub(" ", text)
    text = PER_MONTH_RE.sub(" ", text)
    found = []
    for sym, num in PRICE_RE.findall(text):
        try:
            value = float(num.replace(",", ""))
        except ValueError:
            continue
        if value >= 1:
            found.append((SYMBOLS.get(sym.lower(), sym), value))
    return found


def _fmt(symbol: str, value: float) -> str:
    return f"{symbol}{value:,.0f}" if value >= 100 else f"{symbol}{value:,.2f}"


def _domain(url: str) -> str:
    return urlparse(url).netloc.replace("www.", "") or url


def _read_page(url: str):
    """Open a listing page and return (title, list of prices)."""
    try:
        r = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        html = r.text[:400000]
    except Exception:
        return "", []

    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html)
    title = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""

    # 1) Structured data many shops include: "price": "1299.00"
    prices = []
    pm = re.search(r'"price"\s*:\s*"?(\d+(?:[.,]\d+)*)"?', html)
    cm = re.search(r'"priceCurrency"\s*:\s*"([A-Za-z]{3})"', html)
    if pm:
        try:
            value = float(pm.group(1).replace(",", ""))
            if value >= 1:
                sym = CODES.get(cm.group(1).upper(), cm.group(1).upper() + " ") if cm else ""
                prices.append((sym, value))
        except ValueError:
            pass

    # 2) Otherwise look for price-like text near the top of the page
    if not prices:
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", html)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text)
        prices = _prices_in(title + " " + text[:6000])[:6]
    return title, prices


def _best(prices: list):
    return min(prices, key=lambda p: p[1]) if prices else None


def run(
    product: str,
    region: str = "Any",
    budget: int = 0,
    condition: str = "Any",
    coupons: str = "Yes",
    read_pages: str = "Snippets only (fast)",
    listing_urls: str = "",
) -> dict:
    budget = int(budget or 0)
    region_text = "" if region == "Any" else f" {region}"
    cond_text = "" if condition == "Any" else f"{condition.lower()} "

    sources, seen = [], set()

    # ---------- Step 1a: listing links the user pasted ----------
    user_urls = [u.strip() for u in listing_urls.splitlines() if u.strip().startswith("http")][:5]
    for u in user_urls:
        print(f"Reading your link: {u}")
        title, prices = _read_page(u)
        seen.add(u)
        sources.append({"title": title or u, "url": u, "prices": prices, "origin": "your link"})

    # ---------- Step 1b: web search ----------
    queries = [
        f"{cond_text}{product} price buy online{region_text}",
        f"{cond_text}{product} best price deal{region_text}",
    ]
    print("Searching for listings...")
    for q in queries:
        try:
            results = DDGS().text(q, max_results=8)
        except Exception as e:
            print(f"Search failed: {e}")
            results = []
        for r in results or []:
            url = r.get("href") or ""
            if not url or url in seen:
                continue
            seen.add(url)
            title = r.get("title") or ""
            body = r.get("body") or ""
            sources.append({
                "title": title,
                "url": url,
                "prices": _prices_in(f"{title} {body}"),
                "origin": "search",
            })

    # ---------- Step 1c: optionally read the top listing pages ----------
    if read_pages.startswith("Also"):
        for s in [s for s in sources if s["origin"] == "search"][:4]:
            print(f"Reading listing page: {s['url']}")
            _, page_prices = _read_page(s["url"])
            if page_prices:
                s["prices"] = page_prices

    # ---------- Step 2: deal and coupon news ----------
    deals = []
    if coupons == "Yes":
        print("Checking deal and coupon news...")
        try:
            for r in DDGS().news(f"{product} deal discount coupon offer", timelimit="m", max_results=5) or []:
                deals.append({
                    "title": (r.get("title") or "").strip(),
                    "source": r.get("source") or "",
                    "date": (r.get("date") or "")[:10],
                    "url": r.get("url") or r.get("href") or "",
                    "body": (r.get("body") or "").strip(),
                })
        except Exception as e:
            print(f"News search failed: {e}")

    # ---------- Step 3: calculations done in CODE, not by the AI ----------
    rows = []
    for s in sources:
        best = _best(s["prices"])
        if best:
            rows.append({
                "source": _domain(s["url"]),
                "symbol": best[0],
                "value": best[1],
                "url": s["url"],
            })

    steps_listings = "\n".join(
        f"{i}. **{_domain(s['url'])}** ({s['origin']}) - "
        + (", ".join(_fmt(sym, val) for sym, val in s["prices"][:3]) if s["prices"] else "no price found")
        for i, s in enumerate(sources, start=1)
    ) or "No listings found."
    steps_deals = "\n".join(
        f"- [{d['title']}]({d['url']}) - {d['source']} {d['date']}" for d in deals
    ) or ("No recent deal news found." if coupons == "Yes" else "Not checked.")
    steps = [
        ("\U0001F50E Step 1: Listings and prices found", steps_listings),
        ("\U0001F3F7\ufe0f Step 2: Deal and coupon news", steps_deals),
    ]

    if not rows:
        return {
            "final": (
                f"# Price check: {product}\n\nI found listings but could not read a "
                "price from any of them. Try pasting product page links into "
                "**Listing links**, or switch **Reading depth** to *Also read top "
                "listing pages*.\n\nSome shops block automated readers, so a price "
                "may not be visible to this tool."
            ),
            "steps": steps,
        }

    # Use the most common currency; ignore the rest
    symbols = [r["symbol"] for r in rows]
    primary = max(set(symbols), key=symbols.count)
    ignored = len(rows) - symbols.count(primary)
    rows = [r for r in rows if r["symbol"] == primary]

    values = [r["value"] for r in rows]
    median = statistics.median(values)

    for r in rows:
        if len(rows) >= 3 and r["value"] < 0.5 * median:
            r["note"] = "Unusually low - verify (accessory, used or scam?)"
        elif budget and r["value"] > budget:
            r["note"] = "Over budget"
        elif budget:
            r["note"] = "Within budget"
        else:
            r["note"] = ""

    rows.sort(key=lambda r: r["value"])
    candidates = [r for r in rows if not r["note"].startswith(("Unusually", "Over"))]
    best_row = candidates[0] if candidates else rows[0]
    best_row["note"] = ("Best price" + (" - " + best_row["note"] if best_row["note"] else ""))

    lines = [
        f"**Listings with a price:** {len(rows)} (in {primary})",
        f"**Lowest:** {_fmt(primary, best_row['value'])} at {best_row['source']}  |  "
        f"**Median:** {_fmt(primary, median)}  |  "
        f"**Highest:** {_fmt(primary, max(values))}",
    ]
    if len(rows) > 1 and median > best_row["value"]:
        saving = median - best_row["value"]
        lines.append(
            f"**Saving vs median:** {_fmt(primary, saving)} "
            f"({saving / median * 100:.0f}%)"
        )
    if budget:
        lines.append(f"**Your budget:** {_fmt(primary, budget)}")
    if ignored:
        lines.append(f"*{ignored} listing(s) in other currencies were ignored.*")
    stats_block = "\n\n".join(lines)

    table = "| # | Source | Price | Note | Link |\n|---|---|---|---|---|\n" + "\n".join(
        f"| {i} | {r['source']} | {_fmt(primary, r['value'])} | {r['note']} | [open]({r['url']}) |"
        for i, r in enumerate(rows, start=1)
    )

    # ---------- Step 4: the Deal Analyst agent writes advice from the numbers ----------
    llm = get_llm()
    analyst = Agent(
        role="Deal Analyst",
        goal="Give clear, honest buying advice based only on the price data",
        backstory="A careful shopper who compares prices, spots suspicious deals "
                  "and never invents discounts or coupon codes.",
        llm=llm, verbose=True, max_iter=5,
    )

    deals_text = "\n".join(
        f"- {d['title']} ({d['source']}, {d['date']}): {d['body'][:200]}" for d in deals
    ) or "No deal news available."
    table_text = "\n".join(
        f"{i}. {r['source']}: {_fmt(primary, r['value'])} {r['note']}"
        for i, r in enumerate(rows, start=1)
    )

    task = Task(
        description=(
            f"Product: {product}\n"
            f"Condition wanted: {condition}\nRegion: {region}\n"
            f"Budget: {_fmt(primary, budget) if budget else 'no limit'}\n\n"
            f"Calculated price data (already computed, do not recalculate):\n"
            f"{stats_block}\n\n{table_text}\n\n"
            f"Recent deal and coupon news:\n{deals_text}\n\n"
            "Write in Markdown with exactly these sections:\n"
            "## Best Pick (name the source and price from the data, 2-3 sentences)\n"
            "## How to Save More (3 tips; mention deal news only if it appears above; "
            "NEVER invent coupon codes, discounts or prices)\n"
            "## Watch Out For (3 short warnings about variants and specs, shipping "
            "and taxes, and seller reputation or refurbished items)\n"
            "Use ONLY the data given."
        ),
        expected_output="Best Pick, How to Save More and Watch Out For sections.",
        agent=analyst,
    )
    crew = Crew(agents=[analyst], tasks=[task], process=Process.sequential)
    advice = crew.kickoff().raw

    deals_block = ""
    if deals:
        deals_block = "\n\n## Deal and Coupon News\n" + "\n".join(
            f"- [{d['title']}]({d['url']})" + (f" - {d['source']}" if d["source"] else "")
            + (f", {d['date']}" if d["date"] else "")
            for d in deals
        )

    final = (
        f"# Price Check: {product}\n\n{stats_block}\n\n## Price Comparison\n{table}\n\n"
        f"{advice}{deals_block}\n\n---\n"
        "*Prices are read automatically from search results and web pages. They can "
        "be wrong, outdated, or for a different variant. Always confirm the price, "
        "shipping and taxes on the seller's site before buying.*"
    )
    return {"final": final, "steps": steps}
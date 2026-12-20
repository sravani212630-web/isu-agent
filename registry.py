from dataclasses import dataclass
from typing import Callable

from agents import (
    simple_agent,
    instagram_copywriter,
    sequential_tasks,
    travel_planner,
    multi_agent_flow,
    content_aggregator,
    price_deal_finder,
    saas_pricing,
)


@dataclass(frozen=True)
class InputField:
    name: str                   # must match the run() parameter name
    label: str
    kind: str = "text"          # text | textarea | number | select | multiselect
    default: object = ""
    options: tuple = ()
    placeholder: str = ""
    required: bool = False
    min_value: int = 1
    max_value: int = 14


@dataclass(frozen=True)
class AgentSpec:
    key: str
    name: str
    icon: str
    description: str
    run: Callable[..., object]
    input_label: str = ""       # used when the agent has a single text box
    placeholder: str = ""
    fields: tuple = ()          # used when the agent needs several inputs
    markdown_output: bool = False


MONTHS = (
    "Any", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

AGENTS = [
    AgentSpec(
        key="simple",
        name="Simple Agent",
        icon="\U0001F4AC",
        description="Ask any question and get a short, factual answer.",
        run=simple_agent.run,
        input_label="Your question",
        placeholder="e.g. What is the latest stable version of Python?",
    ),
    AgentSpec(
        key="instagram",
        name="Instagram Copywriter",
        icon="\U0001F4F8",
        description="Researches a topic, writes an Instagram caption, then creates "
                    "a matching image prompt and picture.",
        run=instagram_copywriter.run,
        input_label="Post topic",
        placeholder="e.g. a new wireless headphone",
    ),
    AgentSpec(
        key="sequential",
        name="Sequential Tasks Agents",
        icon="\U0001F9E9",
        description="A generic three-step pipeline: a Research Agent gathers facts "
                    "from the web, an Analyst Agent finds the insights, and a "
                    "Writer Agent turns them into a report.",
        run=sequential_tasks.run,
        markdown_output=True,
        fields=(
            InputField("topic", "Topic", "text",
                       placeholder="e.g. Electric vehicle market in India",
                       required=True),
            InputField("focus", "Focus", "select", default="General overview",
                       options=("General overview", "Pros and cons",
                                "Trends and outlook", "Beginner's guide")),
            InputField("audience", "Audience", "select", default="General reader",
                       options=("General reader", "Business decision-maker",
                                "Student", "Technical reader")),
            InputField("length", "Report length", "select",
                       default="Medium (~400 words)",
                       options=("Short (~200 words)", "Medium (~400 words)",
                                "Long (~700 words)")),
        ),
    ),
    AgentSpec(
        key="travel",
        name="Travel Planning Agents",
        icon="\u2708\ufe0f",
        description="Three agents (Local Expert, Logistics Planner, Travel Concierge) "
                    "research your destination and build a day-by-day itinerary.",
        run=travel_planner.run,
        markdown_output=True,
        fields=(
            InputField("destination", "Destination", "text",
                       placeholder="e.g. Jaipur, India", required=True),
            InputField("origin", "Travelling from (optional)", "text",
                       placeholder="e.g. Delhi"),
            InputField("days", "Number of days", "number",
                       default=3, min_value=1, max_value=7),
            InputField("month", "Travel month", "select",
                       default="Any", options=MONTHS),
            InputField("budget", "Budget level", "select",
                       default="Mid-range", options=("Budget", "Mid-range", "Luxury")),
            InputField("travelers", "Travelling as", "select", default="Couple",
                       options=("Solo", "Couple", "Family with kids", "Friends group")),
            InputField("interests", "Interests", "multiselect",
                       default=("Food", "History & culture"),
                       options=("Food", "History & culture", "Nature", "Adventure",
                                "Shopping", "Nightlife", "Relaxation")),
        ),
    ),
    AgentSpec(
        key="multiflow",
        name="Multi Agent Flow",
        icon="\U0001F500",
        description="A three-step chain: an Innovator proposes product ideas, an "
                    "Analyst scores them, and a Product Manager writes the brief "
                    "for the winner.",
        run=multi_agent_flow.run,
        markdown_output=True,
        fields=(
            InputField("market", "Market or industry", "text",
                       placeholder="e.g. Pet care in India", required=True),
            InputField("target_customer", "Target customer (optional)", "text",
                       placeholder="e.g. First-time dog owners"),
            InputField("product_type", "Product type", "select", default="Any",
                       options=("Any", "Software / SaaS", "Mobile app",
                                "Physical product", "Service")),
            InputField("constraints", "Constraints (optional)", "textarea",
                       placeholder="e.g. 2-person team, 3-month timeline, low budget"),
        ),
    ),
    AgentSpec(
        key="aggregator",
        name="Content Aggregator",
        icon="\U0001F4F0",
        description="Searches recent news on a topic, summarizes each article one "
                    "by one, then a News Editor agent writes a digest with sources.",
        run=content_aggregator.run,
        markdown_output=True,
        fields=(
            InputField("topic", "Topic", "text",
                       placeholder="e.g. Electric vehicles in India", required=True),
            InputField("timeframe", "News from", "select", default="Past week",
                       options=("Past day", "Past week", "Past month")),
            InputField("articles", "Number of articles", "number",
                       default=5, min_value=3, max_value=8),
            InputField("style", "Digest style", "select", default="Bullet digest",
                       options=("Bullet digest", "Newsletter", "Executive brief")),
            InputField("depth", "Reading depth", "select",
                       default="Fast: headlines and snippets",
                       options=("Fast: headlines and snippets",
                                "Slower: read full articles")),
        ),
    ),
    AgentSpec(
        key="pricedeal",
        name="Price Deal Finder",
        icon="\U0001F3F7\ufe0f",
        description="Searches for listings and coupon news, reads prices, "
                    "calculates the best deal in code, and a Deal Analyst agent "
                    "gives buying advice.",
        run=price_deal_finder.run,
        markdown_output=True,
        fields=(
            InputField("product", "Product", "text",
                       placeholder="e.g. Sony WH-1000XM5 headphones", required=True),
            InputField("region", "Region", "select", default="Any",
                       options=("Any", "India", "United States", "United Kingdom",
                                "Canada", "Australia")),
            InputField("budget", "Maximum budget (0 = no limit)", "number",
                       default=0, min_value=0, max_value=10000000),
            InputField("condition", "Condition", "select", default="Any",
                       options=("Any", "New", "Refurbished", "Used")),
            InputField("coupons", "Check deal and coupon news", "select",
                       default="Yes", options=("Yes", "No")),
            InputField("read_pages", "Reading depth", "select",
                       default="Snippets only (fast)",
                       options=("Snippets only (fast)",
                                "Also read top listing pages (slower)")),
            InputField("listing_urls", "Listing links to read (optional, one per line)",
                       "textarea", placeholder="https://..."),
        ),
    ),
    AgentSpec(
        key="saaspricing",
        name="SaaS Pricing",
        icon="\U0001F4B0",
        description="Calculates the monthly subscription price you need from your "
                    "costs, target margin and subscriber estimate (in code), then a "
                    "Pricing Strategist agent explains it and suggests plan packaging.",
        run=saas_pricing.run,
        markdown_output=True,
        fields=(
            InputField("product_name", "Product name (optional)", "text",
                       placeholder="e.g. InvoiceEasy"),
            InputField("category", "What kind of SaaS? (optional)", "text",
                       placeholder="e.g. invoicing tool for freelancers"),
            InputField("currency", "Currency", "select", default="USD",
                       options=("USD", "INR", "GBP", "EUR")),
            InputField("subscribers", "Expected subscribers", "number",
                       default=200, min_value=1, max_value=1000000),
            InputField("fixed_costs", "Fixed monthly costs (hosting, salaries, tools)",
                       "number", default=5000, min_value=0, max_value=100000000),
            InputField("variable_cost", "Variable cost per subscriber per month",
                       "text", default="2.00", placeholder="e.g. 2.50"),
            InputField("payment_fee", "Payment processing fee (% of revenue)",
                       "text", default="2.9", placeholder="e.g. 2.9"),
            InputField("margin", "Target profit margin (%)", "number",
                       default=60, min_value=5, max_value=90),
            InputField("market_check", "Check market pricing on the web", "select",
                       default="No", options=("No", "Yes")),
        ),
    ),
]

# Agents you plan to add later (shown as "Coming soon" in the sidebar)
PLANNED = [
    "Deep Research Agent",
    "Market Research",
]


def get_agent(key: str) -> AgentSpec:
    return next(a for a in AGENTS if a.key == key)

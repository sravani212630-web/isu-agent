from dataclasses import dataclass
from typing import Callable

from agents import (
    simple_agent,
    instagram_copywriter,
    sequential_tasks,
    travel_planner,
    multi_agent_flow,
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
        description="A three-step pipeline: Researcher, then Analyst, then Writer.",
        run=sequential_tasks.run,
        input_label="Topic to research",
        placeholder="e.g. Electric vehicle market in India",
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
]

# Agents you plan to add later (shown as "Coming soon" in the sidebar)
PLANNED = [
    "Content Aggregator",
    "Deep Research Agent",
    "Market Research",
    "Price Deal Finder",
    "SaaS Pricing",
]


def get_agent(key: str) -> AgentSpec:
    return next(a for a in AGENTS if a.key == key)

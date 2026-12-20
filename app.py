import os
import re
import time
import logging
from datetime import datetime

# Set these BEFORE importing crewai (through registry)
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

import requests
import streamlit as st

from registry import AGENTS, PLANNED, get_agent

st.set_page_config(page_title="isu-agent", page_icon="🤖", layout="wide")

st.markdown(
    """
    <style>
        .block-container {padding-top: 2rem; max-width: 1100px;}
        [data-testid="stMetricValue"] {font-size: 1.3rem;}
        div[data-testid="stSidebar"] h1 {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

IMG_RE = re.compile(r"\n*Image saved to:\s*(.+?)\s*$", re.S)

# ---------- session state ----------
if "history" not in st.session_state:
    st.session_state.history = []
if "last" not in st.session_state:
    st.session_state.last = None


# ---------- helpers ----------
def ollama_status():
    """Return (is_online, list_of_installed_models)."""
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        models = [m["name"] for m in r.json().get("models", [])]
        return True, models
    except Exception:
        return False, []


def split_output(raw: str):
    """Separate the text from the 'Image saved to: ...' line, if present."""
    m = IMG_RE.search(raw)
    if m:
        return raw[: m.start()].strip(), m.group(1).strip()
    return raw.strip(), None


def render_fields(agent):
    """Draw the input form for this agent and return the values as a dict."""
    values = {}

    # Simple agents: one text box
    if not agent.fields:
        values["__text__"] = st.text_area(
            agent.input_label,
            placeholder=agent.placeholder,
            height=110,
            key=f"{agent.key}_text",
        )
        return values

    # Agents with several fields: two columns
    cols = st.columns(2)
    for i, f in enumerate(agent.fields):
        wkey = f"{agent.key}_{f.name}"
        with cols[i % 2]:
            if f.kind == "textarea":
                values[f.name] = st.text_area(
                    f.label, value=f.default, placeholder=f.placeholder, key=wkey
                )
            elif f.kind == "number":
                values[f.name] = st.number_input(
                    f.label, min_value=f.min_value, max_value=f.max_value,
                    value=int(f.default), step=1, key=wkey,
                )
            elif f.kind == "select":
                idx = list(f.options).index(f.default) if f.default in f.options else 0
                values[f.name] = st.selectbox(
                    f.label, list(f.options), index=idx, key=wkey
                )
            elif f.kind == "multiselect":
                values[f.name] = st.multiselect(
                    f.label, list(f.options), default=list(f.default), key=wkey
                )
            else:
                values[f.name] = st.text_input(
                    f.label, value=f.default, placeholder=f.placeholder, key=wkey
                )
    return values


def missing_required(agent, values) -> bool:
    if not agent.fields:
        return not values["__text__"].strip()
    return any(
        f.required and not str(values[f.name]).strip() for f in agent.fields
    )


def call_agent(agent, values) -> str:
    if not agent.fields:
        return agent.run(values["__text__"].strip())
    cleaned = {
        k: (v.strip() if isinstance(v, str) else v) for k, v in values.items()
    }
    return agent.run(**cleaned)


def summarize_input(agent, values) -> str:
    if not agent.fields:
        return values["__text__"].strip()
    parts = []
    for f in agent.fields:
        v = values[f.name]
        if isinstance(v, list):
            v = ", ".join(v)
        if str(v).strip():
            parts.append(f"{f.label}: {v}")
    return " | ".join(parts)


def render_result(entry: dict, prefix: str = ""):
    c1, c2, c3 = st.columns(3)
    c1.metric("Agent", entry["agent"])
    c2.metric("Run time", f"{entry['seconds']:.0f} s")
    c3.metric("Finished", entry["time"])

    with st.container(border=True):
        if entry["markdown"]:
            st.markdown(entry["text"])
        else:
            # two trailing spaces + newline = visible line breaks in markdown
            st.markdown(entry["text"].replace("\n", "  \n"))
    if entry.get("steps"):
        with st.expander("🔍 See each agent's output"):
            for title, body in entry["steps"]:
                st.markdown(f"**{title}**")
                st.markdown(body)
                st.divider()
    if entry["image"] and os.path.exists(entry["image"]):
        st.image(entry["image"], caption="Generated image", width=420)

    ext = "md" if entry["markdown"] else "txt"
    st.download_button(
        f"⬇ Download result (.{ext})",
        data=entry["text"],
        file_name=f"{entry['agent_key']}_{entry['id']}.{ext}",
        mime="text/markdown" if entry["markdown"] else "text/plain",
        key=f"dl_{prefix}_{entry['id']}",
    )


# ---------- sidebar ----------
with st.sidebar:
    st.title("🤖 isu-agent")
    st.caption("AI agents running on your own computer")

    key = st.radio(
        "Choose an agent",
        [a.key for a in AGENTS],
        format_func=lambda k: f"{get_agent(k).icon}  {get_agent(k).name}",
    )

    st.divider()
    online, models = ollama_status()
    if online:
        st.success("Ollama: online")
        if models:
            st.caption("Models: " + ", ".join(models))
    else:
        st.error("Ollama: offline")
        st.caption("Start it with `ollama serve` in a new terminal.")

    st.divider()
    with st.expander("Coming soon"):
        for p in PLANNED:
            st.write(f"• {p}")

# ---------- main area ----------
agent = get_agent(key)
st.header(f"{agent.icon} {agent.name}")
st.write(agent.description)

tab_run, tab_hist = st.tabs(["▶ Run", f"🕘 History ({len(st.session_state.history)})"])

with tab_run:
    with st.form(f"form_{agent.key}"):
        values = render_fields(agent)
        submitted = st.form_submit_button(
            "Run agent", type="primary", disabled=not online
        )

    st.caption(
        "Local models can take several minutes. Please don't click other items "
        "while an agent is running."
    )

    if submitted:
        if missing_required(agent, values):
            st.warning("Please fill in the required fields first.")
        else:
            start = time.perf_counter()
            try:
                with st.spinner(f"{agent.name} is working... this can take a few minutes"):
                    raw = call_agent(agent, values)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()


            steps = []
            if isinstance(raw, dict):          # agents that also return their steps
                steps = raw.get("steps", [])
                raw = raw["final"]

            text, image_path = split_output(raw)
            entry = {
                "id": int(time.time() * 1000),
                "agent_key": agent.key,
                "agent": agent.name,
                "icon": agent.icon,
                "input": summarize_input(agent, values),
                "text": text,
                "image": image_path,
                "markdown": agent.markdown_output,
                "steps": steps,
                "seconds": time.perf_counter() - start,
                "time": datetime.now().strftime("%H:%M:%S"),
            }
            st.session_state.history.insert(0, entry)
            st.session_state.last = entry

    last = st.session_state.last
    if last and last["agent_key"] == agent.key:
        st.subheader("Result")
        render_result(last, "run")

with tab_hist:
    if not st.session_state.history:
        st.info("Nothing here yet. Run an agent and it will appear in this list.")
    else:
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.last = None
            st.rerun()
        for e in st.session_state.history:
            title = f"{e['icon']} {e['agent']} · {e['time']} · {e['input'][:50]}"
            with st.expander(title):
                st.markdown(f"**Input:** {e['input']}")
                render_result(e, "hist")

st.divider()
st.caption("isu-agent · built with CrewAI, Ollama and Streamlit")
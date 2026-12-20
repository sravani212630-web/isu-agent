import logging
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

from registry import AGENTS


def ask_field(f):
    """Ask one question in the terminal and convert the answer."""
    default = ", ".join(f.default) if isinstance(f.default, (tuple, list)) else f.default
    hint = f" ({' / '.join(f.options)})" if f.options else ""
    raw = input(f"{f.label}{hint} [{default}]: ").strip()
    if not raw:
        return list(f.default) if isinstance(f.default, tuple) else f.default
    if f.kind == "number":
        return int(raw)
    if f.kind == "multiselect":
        return [x.strip() for x in raw.split(",") if x.strip()]
    return raw


def main():
    print("\n=== isu-agent ===")
    for i, a in enumerate(AGENTS, start=1):
        print(f"{i}. {a.name}")

    choice = input("\nPick an agent number: ").strip()
    if not choice.isdigit() or not (1 <= int(choice) <= len(AGENTS)):
        print("Invalid choice.")
        return
    agent = AGENTS[int(choice) - 1]

    if agent.fields:
        values = {f.name: ask_field(f) for f in agent.fields}
        print(f"\nRunning {agent.name}...\n")
        result = agent.run(**values)
    else:
        text = input(f"{agent.input_label}: ")
        print(f"\nRunning {agent.name}...\n")
        result = agent.run(text)

    print("\n===== FINAL OUTPUT =====\n")
    print(result)


if __name__ == "__main__":
    main()
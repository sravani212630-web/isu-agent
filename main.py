from agents import simple_agent, instagram_copywriter, sequential_tasks
import logging
logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

AGENTS = {
    "1": ("Simple Agent", simple_agent.run, "Ask a question: "),
    "2": ("Instagram Copywriter", instagram_copywriter.run, "Topic for the post: "),
    "3": ("Sequential Tasks Agents", sequential_tasks.run, "Topic to research: "),
}


def main():
    print("\n=== isu-agent ===")
    for key, (name, _, _) in AGENTS.items():
        print(f"{key}. {name}")

    choice = input("\nPick an agent number: ").strip()
    if choice not in AGENTS:
        print("Invalid choice.")
        return

    name, run, prompt = AGENTS[choice]
    user_input = input(prompt)
    print(f"\nRunning {name}... (the first run can take a few minutes)\n")
    result = run(user_input)
    print("\n===== FINAL OUTPUT =====\n")
    print(result)


if __name__ == "__main__":
    main()
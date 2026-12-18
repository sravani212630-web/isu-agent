from crewai import Agent, Task, Crew, Process
from common import get_llm, web_search


def run(question: str) -> str:
    llm = get_llm()

    agent = Agent(
        role="Helpful Assistant",
        goal="Answer the user's question accurately, using web search when useful",
        backstory="A friendly assistant who checks facts before answering.",
        tools=[web_search],
        llm=llm,
        verbose=True,
    )

    task = Task(
        description=f"Answer this question: {question}",
        expected_output="A clear, concise answer.",
         agent=agent,
    )

    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential)
    return crew.kickoff().raw
from crewai import Agent, Task, Crew, Process
from common import get_llm, web_search


def run(topic: str) -> str:
    llm = get_llm()

    researcher = Agent(
        role="Researcher",
        goal="Gather accurate, current information on the topic",
        backstory="A careful researcher who always uses web search.",
        tools=[web_search],
        llm=llm,
        verbose=True,
    )
    analyst = Agent(
        role="Analyst",
        goal="Find the key insights, trends and risks in the research",
        backstory="A sharp analyst who turns raw facts into insights.",
        llm=llm,
        verbose=True,
    )
    writer = Agent(
        role="Writer",
        goal="Write a clear, well-structured summary report",
        backstory="A clear writer who explains things simply.",
        llm=llm,
        verbose=True,
    )

    research_task = Task(
        description=f"Use web_search to research: {topic}. List the key facts with sources.",
        expected_output="A bullet list of facts with source links.",
        agent=researcher,
    )
    analysis_task = Task(
        description="Analyze the research. Identify 3-5 key insights, trends and risks.",
        expected_output="A short analysis with 3-5 insights.",
        agent=analyst,
        context=[research_task],
    )
    report_task = Task(
        description="Write a short report (intro, key insights, conclusion) from the analysis.",
        expected_output="A well-structured report of about 300 words.",
        agent=writer,
        context=[analysis_task],
    )

    crew = Crew(
        agents=[researcher, analyst, writer],
        tasks=[research_task, analysis_task, report_task],
        process=Process.sequential,
    )
    return crew.kickoff().raw
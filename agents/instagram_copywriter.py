from crewai import Agent, Task, Crew, Process
from common import get_llm, web_search


def run(topic: str) -> str:
    llm = get_llm()

    caption_agent = Agent(
        role="Instagram Copywriter",
        goal="Research a topic and write a ready-to-post Instagram caption",
        backstory="An expert social media copywriter who writes hooks, short "
                  "punchy lines, a call to action and relevant hashtags.",
        tools=[web_search],
        llm=llm,
        verbose=True,
    )

    image_agent = Agent(
        role="Image Prompt Engineer",
        goal="Reproduce the caption and append a matching image-generation prompt",
        backstory="A visual director who turns captions into detailed "
                  "text-to-image prompts.",
        llm=llm,
        verbose=True,
    )

    caption_task = Task(
        description=(
            f"Topic: {topic}\n"
            "Use the web_search tool to research the topic, then write ONE "
            "Instagram caption: strong hook, 2-4 short lines, a few emojis, "
            "a call to action, and 5-8 hashtags."
        ),
        expected_output="A single ready-to-post Instagram caption.",
        agent=caption_agent,
    )

    image_task = Task(
        description=(
            "Take the caption from the previous task. Reproduce it exactly, "
            "then add a section 'IMAGE PROMPT:' with one detailed "
            "image-generation prompt (subject, style, lighting, colors, "
            "composition, mood, aspect ratio)."
        ),
        expected_output="The caption followed by 'IMAGE PROMPT:' and the prompt.",
        agent=image_agent,
        context=[caption_task],
    )

    crew = Crew(
        agents=[caption_agent, image_agent],
        tasks=[caption_task, image_task],
        process=Process.sequential,
    )
    return crew.kickoff().raw
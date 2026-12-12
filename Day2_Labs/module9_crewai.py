"""Module 9 lab (framework 2 of 2): the same two-step task in CrewAI.

Task: answer an employee's policy question, then turn the answer into a short email.
  Step 1  research  -> a Researcher agent, which may call the RAG tool
  Step 2  write     -> a Writer agent writes the email from the research

CrewAI style: you describe roles (agents) and jobs (tasks); the crew runs them.
Files needed in the same folder: common.py, rag_tool.py, .env
pip install -U crewai
"""

import os
import time

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")   # no usage data sent to CrewAI

from crewai import Agent, Crew, Process, Task   # noqa: E402
from crewai.tools import tool                   # noqa: E402

from common import get_crewai_llm               # noqa: E402
from rag_tool import rag_answer                 # noqa: E402


# 1. The same RAG lookup, wrapped as a CrewAI tool
@tool("ask_documents")
def ask_documents(question: str) -> str:
    """Answer questions about company policies (security, travel and expenses,
    incident runbook). Returns an answer with citations and its sources."""
    result = rag_answer(question)
    return f"{result['answer']}\nSources: {', '.join(result['sources']) or 'none'}"


llm = get_crewai_llm()

# 2. Two agents (roles)
researcher = Agent(
    role="Policy researcher",
    goal="Find the exact policy answer, with citations, using the ask_documents tool",
    backstory="You never guess. You only report what the company documents say.",
    tools=[ask_documents],
    llm=llm,
    verbose=True,
)
writer = Agent(
    role="Employee communications writer",
    goal="Turn research notes into a short, friendly email",
    backstory="You write clear plain-text emails and keep citation numbers.",
    llm=llm,
    verbose=True,
)

# 3. Two tasks (jobs). The writer's task receives the research task's output as context.
research_task = Task(
    description="Answer this employee question using the ask_documents tool: {question}",
    expected_output="The answer with citation numbers, followed by a 'Sources:' line.",
    agent=researcher,
)
email_task = Task(
    description=(
        "Write a short, friendly email (max 80 words, plain text) answering: {question}. "
        "Use only the research notes and keep the citation numbers."
    ),
    expected_output="A plain-text email of at most 80 words.",
    agent=writer,
    context=[research_task],
)

# 4. The crew runs the tasks in order
crew = Crew(agents=[researcher, writer], tasks=[research_task, email_task],
            process=Process.sequential, verbose=True)


# 5. Run it. verbose=True prints CrewAI's own trace; then summarise each step.
question = "I'm travelling to Tokyo. What is the hotel limit?"
print("Question:", question)

start = time.perf_counter()
result = crew.kickoff(inputs={"question": question})
total = time.perf_counter() - start

print("\n--- CrewAI step summary ---")
for task_output in result.tasks_output:
    print(f"\n[agent: {task_output.agent}]")
    print(f"  output: {task_output.raw}")
print(f"\nTotal: {total:.1f}s")
print("Token usage:", result.token_usage)
print("\n--- Final email ---")
print(result.raw)

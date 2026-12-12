"""Module 9 lab (framework 1 of 2): a two-step task in LangGraph.

Task: answer an employee's policy question, then turn the answer into a short email.
  Step 1  research  -> RAG lookup with citations (rag_tool.rag_answer)
  Step 2  write     -> LLM writes the email from the research

LangGraph style: you draw the flow yourself as a graph of nodes over shared state.
Files needed in the same folder: common.py, rag_tool.py, .env
pip install -U langgraph langchain-openai
"""

import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from common import get_llm
from rag_tool import rag_answer


# 1. Shared state: every node reads it and returns the keys it changes
class State(TypedDict):
    question: str
    research: str
    sources: list
    email: str


# 2. Step 1: research (a plain function call - no LLM decides whether to call it)
def research(state: State) -> dict:
    result = rag_answer(state["question"])
    return {"research": result["answer"], "sources": result["sources"]}


# 3. Step 2: write the email from the research
def write_email(state: State) -> dict:
    prompt = (
        "Write a short, friendly email (max 80 words, plain text) to an employee "
        "answering their question. Use only the research notes and keep the citation numbers.\n\n"
        f"Question: {state['question']}\n"
        f"Research notes: {state['research']}"
    )
    return {"email": get_llm().invoke(prompt).content}


# 4. Wire the graph: START -> research -> write_email -> END
builder = StateGraph(State)
builder.add_node("research", research)
builder.add_node("write_email", write_email)
builder.add_edge(START, "research")
builder.add_edge("research", "write_email")
builder.add_edge("write_email", END)
graph = builder.compile()


# 5. Run it and print the trace: one entry per node, with what it changed
question = "I'm travelling to Tokyo. What is the hotel limit?"
print("Question:", question)
print("\n--- LangGraph trace ---")

final_state = {"question": question}
start = time.perf_counter()
step_start = start
for update in graph.stream({"question": question}, stream_mode="updates"):
    for node, changes in update.items():
        now = time.perf_counter()
        print(f"\n[node: {node}]  {now - step_start:.1f}s")
        for key, value in changes.items():
            print(f"  {key}: {value}")
        final_state.update(changes)
        step_start = now

print(f"\nTotal: {time.perf_counter() - start:.1f}s")
print("\n--- Final email ---")
print(final_state["email"])
print("\nSources:", ", ".join(final_state["sources"]) or "none")

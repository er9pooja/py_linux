"""Module 8 lab: wrap the RAG chain as a tool, give it to an agent,
and reuse it from a package (rag_tool.py).

Files needed in the same folder: common.py, rag_tool.py, .env
Install inside the active virtual environment:
pip install -U langchain langchain-core langchain-community langchain-text-splitters langchain-huggingface langchain-openai sentence-transformers faiss-cpu python-dotenv
"""

from langchain.agents import create_agent
from langchain_core.tools import tool

from common import get_llm
from rag_tool import ask_documents      # the packaged RAG tool


# A second tool, so the agent has to choose (and sometimes combine) tools
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return a * b


agent = create_agent(
    model=get_llm(),
    tools=[ask_documents, multiply],
    system_prompt=(
        "You are a helpful company assistant. "
        "For any question about company policies or runbooks, use the ask_documents tool "
        "and keep its citations and sources in your answer. "
        "Use multiply for arithmetic. Never invent policy details. "
        "If the tool says it could not find the answer, say so."
    ),
)


questions = [
    "What is the hotel limit in Tokyo?",                                   # RAG tool
    "I'm staying 3 nights in Tokyo. What is the most I can claim for the hotel?",  # RAG + multiply
    "What is the company's parental leave policy?",                        # RAG -> not found
    "Hi! What can you help me with?",                                      # no tool needed
]

for question in questions:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})

    print("\n" + "=" * 60)
    print("Question:", question)

    # Show which tools the agent decided to call
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  -> tool call: {call['name']}({call['args']})")

    print("\nAnswer:", result["messages"][-1].content)

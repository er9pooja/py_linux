"""Reusable RAG tool (Module 6 chain packaged for reuse).

Use it in any program or agent:
    from rag_tool import ask_documents      # LangChain tool for agents
    from rag_tool import rag_answer         # plain Python function

The FAISS index is built once and saved in rag_index/.
Delete that folder after changing DOCUMENTS so it is rebuilt.
"""

import re
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from common import get_llm

INDEX_DIR = Path(__file__).parent / "rag_index"
MAX_DISTANCE = 1.2          # L2 distance; lower = stricter
NOT_FOUND = "I could not find this in the documents."

DOCUMENTS = [
    Document(
        page_content=(
            "Report any security incident to the SOC within 1 hour "
            "using the #sec-incident channel or extension 4400. "
            "Passwords must be at least 14 characters and MFA is mandatory."
        ),
        metadata={"source": "security_policy"},
    ),
    Document(
        page_content=(
            "Hotel stays are capped at 180 USD per night, or 260 USD "
            "in high-cost cities such as London, Singapore and Tokyo. "
            "Submit expense claims within 30 days of the trip."
        ),
        metadata={"source": "travel_policy"},
    ),
    Document(
        page_content=(
            "If logs show ERR-5003 (database connection pool exhausted), "
            "restart the tracking-api pods one at a time. "
            "For ERR-4012, enable the cached-tracking fallback flag."
        ),
        metadata={"source": "incident_runbook"},
    ),
]


# ---------- built once, then reused (lru_cache) ----------
@lru_cache(maxsize=1)
def get_vector_db():
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    if INDEX_DIR.exists():
        # Only load an index you created and trust.
        return FAISS.load_local(str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True)

    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)
    chunks = splitter.split_documents(DOCUMENTS)
    counts = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        counts[source] = counts.get(source, 0) + 1
        chunk.metadata["chunk_id"] = f"{source}#{counts[source]}"

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(str(INDEX_DIR))
    return db


@lru_cache(maxsize=1)
def get_chain():
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You answer questions using only the numbered context below.\n"
         "After every fact, cite its source number in square brackets, e.g. [1].\n"
         f"If the context does not contain the answer, reply exactly: {NOT_FOUND}\n"
         "Answer in plain text, no Markdown.\n\n"
         "Context:\n{context}"),
        ("human", "{question}"),
    ])
    return prompt | get_llm() | StrOutputParser()


# ---------- the RAG chain as a plain function ----------
def rag_answer(question: str, k: int = 3) -> dict:
    """retrieve -> assemble -> generate -> cite. Returns {"answer", "sources"}."""
    results = get_vector_db().similarity_search_with_score(question, k=k)
    sources = [doc for doc, distance in results if distance <= MAX_DISTANCE]
    if not sources:
        return {"answer": NOT_FOUND, "sources": []}

    context = "\n\n".join(
        f"[{n}] ({doc.metadata['chunk_id']}) {doc.page_content}" for n, doc in enumerate(sources, start=1)
    )
    answer = get_chain().invoke({"context": context, "question": question})

    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    cited_ids = [sources[n - 1].metadata["chunk_id"] for n in cited if 0 < n <= len(sources)]
    return {"answer": answer, "sources": cited_ids}


# ---------- the same chain wrapped as a tool for agents ----------
@tool
def ask_documents(question: str) -> str:
    """Answer questions about company documents: the security policy (incident
    reporting, passwords, MFA), the travel and expense policy (hotel limits,
    expense deadlines) and the incident runbook (error codes such as ERR-5003).
    Input: one clear, self-contained question. Output: an answer with citations."""
    result = rag_answer(question)
    sources = ", ".join(result["sources"]) or "none"
    return f"{result['answer']}\nSources: {sources}"

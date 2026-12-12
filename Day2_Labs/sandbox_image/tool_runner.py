"""Runs INSIDE the sandbox container. The host never imports this file.

One tool call = one process. Arguments arrive as JSON on stdin:
    echo '{"query": "hotel limit in Tokyo"}' | python3 tool_runner.py search_documents

stdout carries exactly ONE JSON line:  {"ok": true, "result": ...}  or  {"ok": false, "error": "..."}
Everything else (library logs, progress bars) goes to stderr. Exit code 0 = ok, 1 = tool error.

Build-time only (inside docker build):  python3 tool_runner.py --build-index
"""
import contextlib
import json
import os
import sys
from pathlib import Path

# Some sandbox runtimes (e.g. OpenShell exec) do not pass the image's ENV to the process,
# so set the model cache location here. Offline at run time; online only while building.
os.environ.setdefault("HF_HOME", "/opt/agent/hf_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/cache")
if "--build-index" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

INDEX_DIR = Path(__file__).parent / "faiss_index"
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

DOCUMENTS = {
    "security_policy": (
        "Report any security incident to the SOC within 1 hour using the #sec-incident channel "
        "or extension 4400. Passwords must be at least 14 characters and MFA is mandatory."),
    "travel_policy": (
        "Hotel stays are capped at 180 USD per night, or 260 USD in high-cost cities such as "
        "London, Singapore and Tokyo. Submit expense claims within 30 days of the trip."),
    "incident_runbook": (
        "If logs show ERR-5003 (database connection pool exhausted), restart the tracking-api "
        "pods one at a time. For ERR-4012, enable the cached-tracking fallback flag."),
}


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"},
                                 encode_kwargs={"normalize_embeddings": True})


def build_index():
    from langchain_core.documents import Document
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = [Document(page_content=t, metadata={"source": s}) for s, t in DOCUMENTS.items()]
    chunks = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20).split_documents(docs)
    counts = {}
    for c in chunks:
        counts[c.metadata["source"]] = counts.get(c.metadata["source"], 0) + 1
        c.metadata["chunk_id"] = f"{c.metadata['source']}#{counts[c.metadata['source']]}"
    FAISS.from_documents(chunks, get_embeddings()).save_local(str(INDEX_DIR))
    return {"chunks": len(chunks), "index": str(INDEX_DIR)}


# ---------------- the tools ----------------
def search_documents(query: str, k: int = 3):
    """Retrieval only: returns the closest chunks. No LLM, no network, no API key."""
    from langchain_community.vectorstores import FAISS
    db = FAISS.load_local(str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True)
    return [{"chunk_id": d.metadata["chunk_id"], "text": d.page_content, "distance": round(float(s), 3)}
            for d, s in db.similarity_search_with_score(query, k=int(k))]


def multiply(a: float, b: float):
    return float(a) * float(b)


TOOLS = {"search_documents": search_documents, "multiply": multiply}


def main():
    real_stdout = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):       # keep stdout clean for the JSON line
            if sys.argv[1:] == ["--build-index"]:
                result = build_index()
            else:
                name = sys.argv[1] if len(sys.argv) > 1 else ""
                if name not in TOOLS:
                    raise ValueError(f"unknown tool {name!r}; available: {list(TOOLS)}")
                args = json.loads(sys.stdin.read() or "{}")
                result = TOOLS[name](**args)
        real_stdout.write(json.dumps({"ok": True, "result": result}) + "\n")
    except Exception as error:
        real_stdout.write(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"}) + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Module 7 lab: improve retrieval on a weak query type, and evaluate
retrieval configurations against a golden dataset.

Weak query type: exact identifiers (error codes such as ERR-5012).
The runbook has many near-identical entries, so vector search can confuse codes;
keyword search (BM25) matches them exactly.

  Config A: vector only (FAISS)
  Config B: hybrid = BM25 + vector, merged with Reciprocal Rank Fusion (RRF)
  Config C: routed = exact ID match + hybrid for ID queries, vector for the rest

Install inside the active virtual environment:
pip install -U langchain-core langchain-community langchain-huggingface sentence-transformers faiss-cpu rank-bm25
"""

import re

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi


# 1. Sample chunks
chunks = {
    "security#1": "Report any security incident to the SOC within 1 hour using the #sec-incident channel.",
    "security#2": "Passwords must be at least 14 characters long and MFA is mandatory for all accounts.",
    "travel#1": "Hotel stays are capped at 180 USD per night, or 260 USD in high-cost cities such as Tokyo.",
    "travel#2": "Submit expense claims within 30 days of the trip. Items over 25 USD need a receipt.",
    "travel#3": "Economy class is the default for flights under 6 hours; business class needs VP approval.",
    "faq#1": "Domestic parcels can be redirected to a new address for a fee of 4.50 USD.",
    "faq#2": "After three failed delivery attempts the parcel waits at the depot for 7 days.",
}

# Runbook: many look-alike entries. Only the code and one or two words differ,
# which is what real error-code tables look like.
runbook = [
    ("ERR-5010", "database timeout", "restart the api service"),
    ("ERR-5011", "database timeout", "restart the worker service"),
    ("ERR-5012", "database timeout", "restart the scheduler service"),
    ("ERR-5013", "database timeout", "restart the billing service"),
    ("ERR-5020", "database connection refused", "check the api service credentials"),
    ("ERR-5021", "database connection refused", "check the worker service credentials"),
    ("ERR-5022", "database connection refused", "check the scheduler service credentials"),
    ("ERR-5030", "database disk almost full", "purge old api logs"),
    ("ERR-5031", "database disk almost full", "purge old worker logs"),
    ("ERR-5032", "database disk almost full", "purge old scheduler logs"),
]
for code, problem, action in runbook:
    chunks[f"runbook#{code}"] = f"{code}: {problem}. To fix it, {action}."

docs = [Document(page_content=text, metadata={"id": cid}) for cid, text in chunks.items()]


# 2. Golden dataset: question -> the chunk that should be retrieved
golden = [
    # semantic questions (worded differently from the documents)
    {"q": "How fast do I have to report a security problem?", "expected": "security#1", "type": "semantic"},
    {"q": "What's the most I can spend on a hotel in Tokyo?", "expected": "travel#1", "type": "semantic"},
    {"q": "How long do I have to file my expenses?", "expected": "travel#2", "type": "semantic"},
    {"q": "Can I fly business class on a short trip?", "expected": "travel#3", "type": "semantic"},
    {"q": "Can I change where my parcel gets delivered?", "expected": "faq#1", "type": "semantic"},
    {"q": "What happens if nobody is home for the delivery?", "expected": "faq#2", "type": "semantic"},
    # identifier questions (the weak query type)
    {"q": "ERR-5012", "expected": "runbook#ERR-5012", "type": "identifier"},
    {"q": "What do I do about ERR-5011?", "expected": "runbook#ERR-5011", "type": "identifier"},
    {"q": "fix for ERR-5021", "expected": "runbook#ERR-5021", "type": "identifier"},
    {"q": "ERR-5031 steps", "expected": "runbook#ERR-5031", "type": "identifier"},
    {"q": "Seeing ERR-5013 in the logs", "expected": "runbook#ERR-5013", "type": "identifier"},
    {"q": "how to resolve ERR-5022", "expected": "runbook#ERR-5022", "type": "identifier"},
]


# 3. Vector search with FAISS
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vector_db = FAISS.from_documents(docs, embeddings)


def vector_search(query, k=3):
    return [d.metadata["id"] for d in vector_db.similarity_search(query, k=k)]


# 4. Keyword search with BM25
STOP_WORDS = {"a", "an", "the", "for", "of", "to", "in", "on", "is", "do", "i", "my",
              "what", "how", "can", "about", "it"}


def tokenize(text):
    # keep codes like "err-5012" as one token; ignore case, punctuation and stop-words
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOP_WORDS]


ids = list(chunks)
bm25 = BM25Okapi([tokenize(text) for text in chunks.values()])


def bm25_search(query, k=3):
    scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(ids)), key=lambda i: scores[i], reverse=True)
    return [ids[i] for i in ranked[:k] if scores[i] > 0]   # only real keyword matches


# 5. Config B: hybrid search = BM25 + vector, merged with Reciprocal Rank Fusion
def hybrid_search(query, k=3, candidates=6, rrf_k=60):
    scores = {}
    # BM25 first, so when scores tie an exact keyword match wins
    for ranked in (bm25_search(query, candidates), vector_search(query, candidates)):
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0) + 1 / (rrf_k + rank)   # RRF formula
    return sorted(scores, key=scores.get, reverse=True)[:k]


# 6. Config C: route by query type
#    - query contains an ID  -> chunks with that exact ID first, then hybrid results
#    - otherwise             -> vector only (best for differently worded questions)
ID_PATTERN = re.compile(r"\b[A-Z]{2,}-\d+\b")   # matches ERR-5012, SEC-07, RB-12 ...


def routed_search(query, k=3):
    found_ids = ID_PATTERN.findall(query.upper())
    if not found_ids:
        return vector_search(query, k)
    exact = [cid for cid, text in chunks.items() if any(i in text for i in found_ids)]
    rest = [cid for cid in hybrid_search(query, k) if cid not in exact]
    return (exact + rest)[:k]


# 7. Evaluation: Hit@1, Hit@3 and MRR (mean reciprocal rank), per query type
def evaluate(search, items, k=3):
    hit1 = hit3 = rr = 0
    for item in items:
        results = search(item["q"], k)
        if item["expected"] in results:
            rank = results.index(item["expected"]) + 1
            hit1 += rank == 1
            hit3 += 1
            rr += 1 / rank
    n = len(items)
    return hit1 / n, hit3 / n, rr / n


configs = {
    "A: vector only": vector_search,
    "B: hybrid (BM25 + vector)": hybrid_search,
    "C: routed by query type": routed_search,
}

print(f"{'Config':<28}{'Query type':<12}{'Hit@1':>7}{'Hit@3':>7}{'MRR':>7}")
print("-" * 61)
for name, search in configs.items():
    for qtype in ("semantic", "identifier", "all"):
        items = golden if qtype == "all" else [g for g in golden if g["type"] == qtype]
        h1, h3, mrr = evaluate(search, items)
        print(f"{name:<28}{qtype:<12}{h1:>7.2f}{h3:>7.2f}{mrr:>7.2f}")
    print()


# 8. Look at every question side by side: top result per config
print("Top result per config (OK = correct):")
for item in golden:
    row = f"  {item['q'][:34]:<36}"
    for name, search in configs.items():
        top = search(item["q"], 1)[0]
        row += f"{name[0]}: {'OK' if top == item['expected'] else 'XX'}  "
    print(row + f"(expected {item['expected']})")

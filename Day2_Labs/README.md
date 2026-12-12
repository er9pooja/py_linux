# Day 2 labs: retrieval evaluation, agent frameworks, the sandboxed harness

Same `.env` and `common.py` as Day 1. Install: `pip install rank-bm25 faiss-cpu langgraph crewai`
(AutoGen is optional, slide only). Modules 11–12 need the NVIDIA OpenShell CLI (Linux, or Windows via WSL 2); each file
has commented Docker lines as a fallback.

| Module | File | What it shows |
|---|---|---|
| 7 | `module7_hybrid_eval.py` | Golden set (6 semantic + 6 identifier questions); configs A vector, B hybrid (BM25 + RRF), C routed; Hit@1, Hit@3 and MRR per type |
| 8 | `rag_tool.py`, `module8_rag_agent.py` | Milestone 2: `rag_answer()` and the `ask_documents` tool, a cached FAISS index (`rag_index/`), an agent with `ask_documents` + `multiply` |
| 9 | `module9_langgraph.py`, `module9_crewai.py` | The same two-step task (research, then email) in two frameworks, with traces |
| 10 | `module10_harness.py` | A harness with step limit, timeouts, retry budget, `audit.jsonl`; STOP-file kill switch (`--max-steps 2`, `--demo-kill 1`) |
| 11 | `module11_short.py` (`module11_async_sandbox.py` is the long version) | Async harness; one disposable OpenShell sandbox per run (`sandbox_policy.yaml`, no network) |
| 12 | `module12_short.py` (`module12_sandboxed_tools.py` is the long version), `sandbox_image/` | Milestone 3: tools, including retrieval, run inside the sandbox; hostname/whoami proof; `sandbox_log.jsonl`. Build first: `bash build_sandbox_image.sh` |

"""Module 16: instrument the harness with full tracing (Langfuse), and use the
trace to debug a deliberately broken run.

Trace layout (one trace per agent run):
  agent-run                    (agent)       question -> final answer
  ├─ model-call-1              (generation)  model, tokens, cost, latency, tool calls requested
  ├─ tool:search_documents     (tool)        arguments -> result
  │   └─ sandbox-exec          (span)        command, stdin, exit code, stdout, stderr
  ├─ model-call-2 ...

Langfuse keys in .env (free account at https://cloud.langfuse.com, or self-hosted):
  LANGFUSE_PUBLIC_KEY=pk-lf-...   LANGFUSE_SECRET_KEY=sk-lf-...   LANGFUSE_HOST=https://cloud.langfuse.com
Without keys, the same trace is printed in the terminal only.

Uses the Module 12 sandbox image (agent-tools:latest).
Run:   python module16_tracing.py --broken    # 1. a run that fails: read the trace, find the bug
       python module16_tracing.py             # 2. the fixed run
pip install -U langfuse
"""
import argparse
import asyncio
import json
import os
import time
import uuid
from contextlib import contextmanager, nullcontext

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm

lf = None
if os.getenv("LANGFUSE_PUBLIC_KEY"):
    from langfuse import get_client
    lf = get_client()

IMAGE, RUNNER = "agent-tools:latest", "/opt/agent/tool_runner.py"
NAME = f"trace-{uuid.uuid4().hex[:8]}"
MAX_STEPS = 6
PRICE_IN, PRICE_OUT = 1.25, 10.00     # USD per 1M tokens: EXAMPLE prices, set your own Azure prices
BROKEN = False

CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", IMAGE,
          "--policy", "sandbox_policy.yaml", "--detach", "--no-keep", "--", "sleep", "900"]
EXEC = ["openshell", "sandbox", "exec", "-n", NAME, "--"]
DELETE = ["openshell", "sandbox", "delete", NAME]
# No OpenShell? Plain Docker (comment out the three lines above):
# CREATE = ["docker", "run", "-d", "--rm", "--network", "none", "--name", NAME, IMAGE, "sleep", "900"]
# EXEC = ["docker", "exec", "-i", NAME]
# DELETE = ["docker", "rm", "-f", NAME]


# ---------------- tracing helper: Langfuse + a local copy for the terminal ----------------
LOCAL, DEPTH = [], [0]
lf_trace_id = []


@contextmanager
def traced(name, as_type="span", **fields):
    """One observation. Records to Langfuse (if configured) and to LOCAL for printing."""
    record = {"depth": DEPTH[0], "name": name, "type": as_type, "level": "DEFAULT",
              "note": "", "tokens": 0, "cost": 0.0}
    LOCAL.append(record)
    DEPTH[0] += 1
    start = time.perf_counter()
    cm = lf.start_as_current_observation(name=name, as_type=as_type, **fields) if lf else nullcontext()
    with cm as obs:
        def update(**kw):
            if obs:
                obs.update(**kw)
            record["level"] = kw.get("level", record["level"])
            record["note"] = kw.get("status_message", record["note"])
            usage = kw.get("usage_details") or {}
            record["tokens"] += usage.get("input", 0) + usage.get("output", 0)
            record["cost"] += sum((kw.get("cost_details") or {}).values())
        try:
            yield update
        except BaseException as error:
            update(level="ERROR", status_message=repr(error)[:200])
            raise
        finally:
            DEPTH[0] -= 1
            record["seconds"] = time.perf_counter() - start


# ---------------- sandbox calls, traced ----------------
async def run(cmd, stdin="", timeout=90):
    proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout)
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def sandbox_exec(argv, stdin=""):
    with traced("sandbox-exec", input={"argv": argv, "stdin": stdin}) as span:
        code, out, err = await run(EXEC + argv, stdin)
        reason = ""
        if code:                                   # why did it fail? (JSON error on stdout, else stderr)
            try:
                reason = json.loads(out.strip().splitlines()[-1]).get("error", "")
            except (IndexError, json.JSONDecodeError):
                reason = (err.strip().splitlines() or [""])[-1]
        span(output={"exit_code": code, "stdout": out[-1000:], "stderr": err[-1000:]},
             level="ERROR" if code else "DEFAULT", status_message=reason[:150])
        return code, out, err


async def exec_tool(name, args):
    code, out, err = await sandbox_exec(["python3", RUNNER, name], json.dumps(args))
    try:
        reply = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return f"Error: no valid result (exit code {code})"
    return reply["result"] if code == 0 and reply.get("ok") else f"Error: {reply.get('error')}"


@tool
async def search_documents(query: str) -> str:
    """Search company documents (security, travel and expense policy, incident runbook).
    Returns text chunks with ids to cite, e.g. [travel_policy#1]."""
    args = {"question": query} if BROKEN else {"query": query}     # <-- the deliberate bug
    result = await exec_tool("search_documents", args)
    if isinstance(result, str):
        return "No results."                       # a second mistake: the error is hidden from the model
    return "\n".join(f"[{c['chunk_id']}] {c['text']}" for c in result)


@tool
async def multiply(a: float, b: float) -> str:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return str(await exec_tool("multiply", {"a": a, "b": b}))


TOOLS = {t.name: t for t in [search_documents, multiply]}


# ---------------- the agent loop, traced ----------------
async def agent(question):
    model = get_llm().bind_tools(list(TOOLS.values()))
    messages = [SystemMessage("For policy questions call search_documents and cite chunk ids. "
                              "Use multiply for arithmetic. If you cannot find the answer, say so."),
                HumanMessage(question)]
    with traced("agent-run", as_type="agent", input=question) as run_span:
        if lf:
            lf_trace_id.append(lf.get_current_trace_id())
        for step in range(1, MAX_STEPS + 1):
            with traced(f"model-call-{step}", as_type="generation",
                        model=os.getenv("AZURE_AI_DEPLOYMENT"), input=[m.content for m in messages]) as gen:
                reply = await model.ainvoke(messages)
                usage = reply.usage_metadata or {}
                tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
                gen(output={"content": reply.content, "tool_calls": reply.tool_calls},
                    usage_details={"input": tin, "output": tout},
                    cost_details={"input": tin * PRICE_IN / 1e6, "output": tout * PRICE_OUT / 1e6})
            messages.append(reply)
            if not reply.tool_calls:
                run_span(output=reply.content)
                return reply.content
            for call in reply.tool_calls:
                with traced(f"tool:{call['name']}", as_type="tool", input=call["args"]) as tspan:
                    result = str(await TOOLS[call["name"]].ainvoke(call["args"]))
                    tspan(output=result, level="WARNING" if result == "No results." else "DEFAULT",
                          status_message="tool returned no results" if result == "No results." else "")
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        run_span(level="ERROR", status_message=f"step limit ({MAX_STEPS}) reached")
        return f"Stopped after {MAX_STEPS} steps."


def print_trace():
    print("\n========== TRACE ==========")
    for r in LOCAL:
        flag = {"ERROR": "  <-- ERROR", "WARNING": "  <-- WARNING"}.get(r["level"], "")
        extra = f"  {r['tokens']} tok  ${r['cost']:.5f}" if r["type"] == "generation" else ""
        print(f"{'   ' * r['depth']}{r['name']:<24} {r['seconds']:6.2f}s{extra}{flag}"
              + (f"  ({r['note']})" if r["note"] else ""))
    gens = [r for r in LOCAL if r["type"] == "generation"]
    print(f"\nTotals: {len(gens)} model calls, {sum(r['tokens'] for r in gens)} tokens, "
          f"${sum(r['cost'] for r in gens):.5f}, {LOCAL[0]['seconds']:.1f}s")


async def main():
    code, out, err = await run(CREATE, timeout=300)
    if code != 0:
        print("Could not create the sandbox:", err or out)
        return
    try:
        answer = await agent("I'm staying 3 nights in Tokyo. What is the most I can claim for the hotel?")
    finally:
        await run(DELETE, timeout=120)
    print("ANSWER:", answer)
    print_trace()
    if lf:
        lf.flush()                                 # send buffered spans before the program exits
        try:
            print("Langfuse trace:", lf.get_trace_url(trace_id=lf_trace_id[0]))
        except Exception:                          # Langfuse unreachable: the ID still finds the trace
            print("Langfuse trace id:", lf_trace_id[0] if lf_trace_id else "unknown")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--broken", action="store_true", help="run with the deliberate bug")
    BROKEN = parser.parse_args().broken
    asyncio.run(main())

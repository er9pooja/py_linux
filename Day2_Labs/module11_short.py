"""Module 11 (short): async harness + one disposable sandbox per agent run.

Needs: Python 3.11+, Docker running, NVIDIA OpenShell CLI (Linux, or Windows via WSL 2).
Files in the same folder: common.py, rag_tool.py, sandbox_policy.yaml, .env
Setup once:  bash build_sandbox_image.sh   (the policy runs tools as user 'sandbox')
Run:   python module11_short.py
"""
import asyncio
import uuid
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm
from rag_tool import ask_documents, get_vector_db

MAX_STEPS = 6
KILL_SWITCH = Path("STOP")
NAME = f"agent-{uuid.uuid4().hex[:8]}"          # a new sandbox name for every run

# Sandbox commands: NVIDIA OpenShell
CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", "agent-tools:latest",   # has user 'sandbox'
          "--policy", "sandbox_policy.yaml",
          "--detach", "--no-keep", "--", "sleep", "900"]     # deletes itself after 15 min anyway
EXEC = ["openshell", "sandbox", "exec", "-n", NAME, "--"]
DELETE = ["openshell", "sandbox", "delete", NAME]
# No OpenShell? Plain Docker works the same way (comment out the three lines above):
# CREATE = ["docker", "run", "-d", "--rm", "--network", "none", "--name", NAME, "python:3.12-slim", "sleep", "900"]
# EXEC = ["docker", "exec", "-i", NAME]
# DELETE = ["docker", "rm", "-f", NAME]


async def run(cmd, timeout=60):
    """Run a command without blocking. On timeout the process is killed."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"timed out after {timeout}s"
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


@tool
async def run_in_sandbox(command: str) -> str:
    """Run a Linux shell command inside this run's disposable sandbox (no network)."""
    code, out, err = await run(EXEC + ["sh", "-c", command], timeout=30)
    return f"exit_code: {code}\nstdout: {out.strip()}\nstderr: {err.strip()}"


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return a * b


TOOLS = {t.name: t for t in [ask_documents, multiply, run_in_sandbox]}


async def agent(question):
    model = get_llm().bind_tools(list(TOOLS.values()))
    messages = [
        SystemMessage("Use ask_documents for policy questions, multiply for arithmetic and "
                      "run_in_sandbox for shell commands. Answer in plain text."),
        HumanMessage(question),
    ]
    for step in range(1, MAX_STEPS + 1):                     # hard step limit
        if KILL_SWITCH.exists():                             # kill switch
            return "killed", "Stopped by the kill switch."
        reply = await asyncio.wait_for(model.ainvoke(messages), 60)
        messages.append(reply)
        print(f"[step {step}] tools: {[c['name'] for c in reply.tool_calls] or 'none - final answer'}")
        if not reply.tool_calls:
            return "completed", reply.content
        for call in reply.tool_calls:
            tool_ = TOOLS.get(call["name"])
            try:
                result = await asyncio.wait_for(tool_.ainvoke(call["args"]), 60) if tool_ else "Error: unknown tool"
            except Exception as error:                       # timeout or tool error
                result = f"Error: {error!r}"
            print(f"   {call['name']}({call['args']}) -> {str(result)[:100]!r}")
            messages.append(ToolMessage(str(result), tool_call_id=call["id"]))
    return "step_limit", f"Stopped after {MAX_STEPS} steps."


async def main():
    get_vector_db()                                          # warm up the RAG index first
    print(f"Creating sandbox {NAME} ...")
    code, out, err = await run(CREATE, timeout=300)
    if code != 0:
        print("Could not create the sandbox:", err or out)
        return
    try:
        status, answer = await agent(
            "Work out the most I can claim for 3 nights in Tokyo, then write it to claim.txt "
            "in the sandbox and show the file.")
    finally:                                                 # always delete, even after an error
        await run(DELETE)
        print(f"Deleted sandbox {NAME}")
    print(f"\nstatus: {status}\n{answer}")


asyncio.run(main())

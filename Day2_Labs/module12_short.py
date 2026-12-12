"""Module 12 (short): the agent's tools, including retrieval, run INSIDE the container.

The host keeps only the model (and the Azure key). Each tool call is executed in the
sandbox with:   python3 /opt/agent/tool_runner.py <tool>   (arguments as JSON on stdin)
and returns one JSON line on stdout, logs on stderr, and an exit code.

Setup once:  bash build_sandbox_image.sh
Files:       common.py, sandbox_policy.yaml, sandbox_image/, .env
Run:         python module12_short.py
"""
import asyncio
import json
import uuid

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm

MAX_STEPS = 6
IMAGE = "agent-tools:latest"                 # built from sandbox_image/Dockerfile
RUNNER = "/opt/agent/tool_runner.py"         # the tool code inside the image
NAME = f"agent-{uuid.uuid4().hex[:8]}"

# Sandbox commands: NVIDIA OpenShell
CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", IMAGE,
          "--policy", "sandbox_policy.yaml", "--detach", "--no-keep", "--", "sleep", "900"]
EXEC = ["openshell", "sandbox", "exec", "-n", NAME,
        "--env", "HF_HOME=/opt/agent/hf_cache", "--env", "HF_HUB_OFFLINE=1", "--"]   # model baked into the image
DELETE = ["openshell", "sandbox", "delete", NAME]
# No OpenShell (e.g. Windows + Docker Desktop)? Use plain Docker instead:
# CREATE = ["docker", "run", "-d", "--rm", "--network", "none", "--name", NAME, IMAGE, "sleep", "900"]
# EXEC = ["docker", "exec", "-i", NAME]
# DELETE = ["docker", "rm", "-f", NAME]


async def run(cmd, stdin="", timeout=90):
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"timed out after {timeout}s"
    code, out, err = proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")
    # Baseline log: every command, its exit code and output
    with open("sandbox_log.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps({"cmd": cmd, "stdin": stdin, "exit_code": code,
                              "stdout": out[-500:], "stderr": err[-500:]}) + "\n")
    return code, out, err


async def exec_tool(name, args):
    """Run one tool inside the sandbox and read its JSON result safely."""
    code, out, err = await run(EXEC + ["python3", RUNNER, name], stdin=json.dumps(args))
    try:
        reply = json.loads(out.strip().splitlines()[-1])     # the last stdout line is the result
    except (IndexError, json.JSONDecodeError):
        return f"Error: no valid result (exit code {code}): {err[-200:]}"
    if code != 0 or not reply.get("ok"):
        return f"Error: {reply.get('error')} (exit code {code})"
    return reply["result"]


# Tool definitions live on the host; the work happens in the sandbox.
@tool
async def search_documents(query: str) -> str:
    """Search company documents (security, travel and expense policy, incident runbook).
    Returns matching text chunks with ids to cite, e.g. [travel_policy#1]."""
    result = await exec_tool("search_documents", {"query": query})
    if isinstance(result, str):                              # an error message
        return result
    return "\n".join(f"[{c['chunk_id']}] {c['text']}" for c in result)


@tool
async def multiply(a: float, b: float) -> str:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return str(await exec_tool("multiply", {"a": a, "b": b}))


@tool
async def run_in_sandbox(command: str) -> str:
    """Run a Linux shell command in the sandbox (no network)."""
    code, out, err = await run(EXEC + ["sh", "-c", command], timeout=30)
    return f"exit_code: {code}\nstdout: {out.strip()}\nstderr: {err.strip()}"


TOOLS = {t.name: t for t in [search_documents, multiply, run_in_sandbox]}


async def agent(question):
    model = get_llm().bind_tools(list(TOOLS.values()))
    messages = [
        SystemMessage("For policy questions call search_documents, answer only from the chunks and "
                      "cite their ids. Use multiply for arithmetic and run_in_sandbox for shell commands. "
                      "Plain text only."),
        HumanMessage(question),
    ]
    for step in range(1, MAX_STEPS + 1):
        reply = await asyncio.wait_for(model.ainvoke(messages), 60)
        messages.append(reply)
        print(f"[step {step}] tools: {[c['name'] for c in reply.tool_calls] or 'none - final answer'}")
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            tool_ = TOOLS.get(call["name"])
            result = await tool_.ainvoke(call["args"]) if tool_ else "Error: unknown tool"
            print(f"   [in sandbox] {call['name']}({call['args']}) -> {str(result)[:100]!r}")
            messages.append(ToolMessage(str(result), tool_call_id=call["id"]))
    return f"Stopped after {MAX_STEPS} steps."


async def main():
    print(f"Creating sandbox {NAME} from {IMAGE} ...")
    code, out, err = await run(CREATE, timeout=300)
    if code != 0:
        print("Could not create the sandbox:", err or out)
        return
    try:
        code, out, _ = await run(EXEC + ["sh", "-c", "echo host=$(hostname) user=$(whoami)"])
        print("Tools run in:", out.strip())
        answer = await agent("I'm staying 3 nights in Tokyo. What is the most I can claim for the hotel? "
                             "Save the answer to claim.txt in the sandbox and show the file.")
    finally:
        await run(DELETE)
        print(f"Deleted sandbox {NAME}")
    print("\n" + answer)
    print("\nEvery sandbox command is logged in sandbox_log.jsonl")


asyncio.run(main())

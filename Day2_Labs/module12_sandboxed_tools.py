"""Module 12 lab: connect the harness to the sandbox, so the agent's tools,
including the retrieval tool, execute INSIDE the container, not on the host.

  host (this file)                         sandbox container (sandbox_image/)
  ----------------                         ----------------------------------
  model calls (Azure key stays here)
  tool registry: names + argument schemas
  for each tool call:  exec  ------------>  python3 /opt/agent/tool_runner.py <tool>
                       args as JSON stdin   search_documents / multiply / sh -c
                       <------------ stdout one JSON line, stderr logs, exit code
  baseline log: every command, output, exit code -> audit.jsonl

The sandbox has no network and no API key: it only retrieves; the host model answers.

Setup (once):  bash build_sandbox_image.sh
Run:
  python module12_sandboxed_tools.py                    # NVIDIA OpenShell sandbox (Linux / WSL 2)
  python module12_sandboxed_tools.py --sandbox docker   # plain Docker container (works on Windows)
Needs: Python 3.11+, common.py, .env, sandbox_image/
"""

import argparse
import asyncio
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from common import get_llm

IMAGE = "agent-tools:latest"
RUNNER = "/opt/agent/tool_runner.py"
MAX_STEPS = 8
MODEL_TIMEOUT = 60
TOOL_TIMEOUT = 90             # includes loading the embedding model inside the container
SANDBOX_LIFETIME = 900        # the sandbox removes itself after this, even if we crash
RETRY_BUDGET = 2
MAX_RESULT_CHARS = 3000
KILL_SWITCH = Path("STOP")
AUDIT_LOG = Path("audit.jsonl")
POLICY_FILE = Path("sandbox_policy.yaml")

# No network_policies -> all outbound traffic denied. /opt/agent (tools, model, index) is read-only.
POLICY_YAML = """\
version: 1
filesystem_policy:
  include_workdir: true
  read_only: [/usr, /lib, /proc, /dev/urandom, /etc, /var/log, /opt/agent]
  read_write: [/sandbox, /tmp, /dev/null]
landlock:
  compatibility: best_effort
process:
  run_as_user: sandbox
  run_as_group: sandbox
"""


def audit(run_id, step, event, **data):
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "run_id": run_id, "step": step, "event": event, **data}
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


async def run_cmd(argv, timeout, stdin_text=None):
    """Run a host command (never through a shell). Returns (exit_code, stdout, stderr)."""
    proc = await asyncio.create_subprocess_exec(
        *argv, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        async with asyncio.timeout(timeout):
            out, err = await proc.communicate(stdin_text.encode() if stdin_text else None)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"timed out after {timeout}s"
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


# ---------------- sandboxes ----------------
class Sandbox:
    """Shared logic: run a tool inside the container and read its result safely."""
    current_step = 0

    def __init__(self, run_id):
        self.run_id = run_id
        self.name = f"agent-{run_id}"

    def exec_argv(self, argv):            # subclasses: how to exec into their container
        raise NotImplementedError

    async def exec(self, argv, stdin_text=None, timeout=TOOL_TIMEOUT):
        """Run one command in the sandbox and log it: command, exit code, stdout, stderr."""
        start = time.perf_counter()
        code, out, err = await run_cmd(self.exec_argv(argv), timeout, stdin_text)
        audit(self.run_id, self.current_step, "sandbox_exec", sandbox=self.name, argv=argv,
              stdin=(stdin_text or "")[:300], exit_code=code, seconds=round(time.perf_counter() - start, 2),
              stdout=out[-1000:], stderr=err[-1000:])
        return code, out, err

    async def call_tool(self, name, args):
        """Cross the boundary: args go in as JSON on stdin, one JSON line comes back on stdout."""
        code, out, err = await self.exec(["python3", RUNNER, name], stdin_text=json.dumps(args))
        lines = [line for line in out.splitlines() if line.strip()]
        try:
            reply = json.loads(lines[-1])                      # never trust stdout blindly
        except (IndexError, json.JSONDecodeError):
            return f"Error: tool {name} gave no valid result (exit code {code}). stderr: {err[-300:]}"
        if code != 0 or not reply.get("ok"):
            return f"Error: {reply.get('error', 'unknown error')} (exit code {code})"
        return reply["result"]


class OpenShellSandbox(Sandbox):
    async def __aenter__(self):
        if shutil.which("openshell") is None:
            raise RuntimeError("openshell CLI not found. Install it, or use --sandbox docker.")
        POLICY_FILE.write_text(POLICY_YAML)
        argv = ["openshell", "sandbox", "create", "--name", self.name, "--from", IMAGE,
                "--policy", str(POLICY_FILE), "--no-auto-providers", "--detach", "--no-keep",
                "--", "sleep", str(SANDBOX_LIFETIME)]
        print(f"Creating OpenShell sandbox {self.name} from {IMAGE} ...")
        code, out, err = await run_cmd(argv, timeout=300)
        audit(self.run_id, 0, "sandbox_create", sandbox=self.name, argv=argv, exit_code=code, stderr=err[-500:])
        if code != 0:
            raise RuntimeError(f"sandbox create failed ({code}): {err.strip() or out.strip()}")
        return self

    def exec_argv(self, argv):
        return ["openshell", "sandbox", "exec", "-n", self.name, "--timeout", str(TOOL_TIMEOUT),
                "--env", "HF_HOME=/opt/agent/hf_cache", "--env", "HF_HUB_OFFLINE=1", "--", *argv]

    async def __aexit__(self, *exc):
        code, _, err = await run_cmd(["openshell", "sandbox", "delete", self.name], timeout=120)
        audit(self.run_id, -1, "sandbox_delete", sandbox=self.name, exit_code=code, stderr=err[-300:])
        print(f"Deleted sandbox {self.name} (exit code {code})")


class DockerSandbox(Sandbox):
    """Plain Docker: real container isolation, no network. No OpenShell policies or gateway."""
    async def __aenter__(self):
        argv = ["docker", "run", "-d", "--rm", "--name", self.name, "--network", "none",
                "--memory", "2g", "--cpus", "2", "--read-only", "--tmpfs", "/tmp", "--tmpfs", "/sandbox:uid=10001",
                IMAGE, "sleep", str(SANDBOX_LIFETIME)]
        print(f"Starting Docker container {self.name} from {IMAGE} ...")
        code, out, err = await run_cmd(argv, timeout=120)
        audit(self.run_id, 0, "sandbox_create", sandbox=self.name, argv=argv, exit_code=code, stderr=err[-500:])
        if code != 0:
            raise RuntimeError(f"docker run failed ({code}): {err.strip()}")
        return self

    def exec_argv(self, argv):
        return ["docker", "exec", "-i", self.name, *argv]

    async def __aexit__(self, *exc):
        code, _, err = await run_cmd(["docker", "rm", "-f", self.name], timeout=60)
        audit(self.run_id, -1, "sandbox_delete", sandbox=self.name, exit_code=code, stderr=err[-300:])
        print(f"Removed container {self.name} (exit code {code})")


# ---------------- tool registry: definitions on the host, execution in the sandbox ----------------
class SearchArgs(BaseModel):
    query: str = Field(description="A clear, self-contained search question")
    k: int = Field(default=3, ge=1, le=5, description="Number of chunks to return")


class MultiplyArgs(BaseModel):
    a: float
    b: float


class ShellArgs(BaseModel):
    command: str = Field(description="A Linux shell command")


def build_tools(sandbox):
    async def search_documents(query: str, k: int = 3) -> str:
        result = await sandbox.call_tool("search_documents", {"query": query, "k": k})
        if isinstance(result, str):                               # an error message
            return result
        return "\n".join(f"[{c['chunk_id']}] (distance {c['distance']}) {c['text']}" for c in result)

    async def multiply(a: float, b: float) -> str:
        return str(await sandbox.call_tool("multiply", {"a": a, "b": b}))

    async def run_in_sandbox(command: str) -> str:
        code, out, err = await sandbox.exec(["sh", "-c", command], timeout=30)
        return f"exit_code: {code}\nstdout: {out.strip()[:1500]}\nstderr: {err.strip()[:500]}"

    return [
        StructuredTool.from_function(
            coroutine=search_documents, name="search_documents", args_schema=SearchArgs,
            description="Search company documents (security policy, travel and expense policy, "
                        "incident runbook). Returns matching text chunks with ids for citations."),
        StructuredTool.from_function(
            coroutine=multiply, name="multiply", args_schema=MultiplyArgs,
            description="Multiply two numbers, e.g. a nightly hotel rate times the number of nights."),
        StructuredTool.from_function(
            coroutine=run_in_sandbox, name="run_in_sandbox", args_schema=ShellArgs,
            description="Run a Linux shell command in the sandbox's /sandbox folder. No network access."),
    ]


class KillSwitchPulled(Exception):
    pass


# ---------------- the async harness (same loop as Module 11) ----------------
class AsyncHarness:
    def __init__(self, run_id, sandbox, max_steps=MAX_STEPS):
        self.run_id, self.sandbox, self.max_steps = run_id, sandbox, max_steps
        self.step, self.retries_left = 0, RETRY_BUDGET
        tools = build_tools(sandbox)
        self.tools = {t.name: t for t in tools}
        self.model = get_llm().bind_tools(tools)

    def audit(self, event, **data):
        audit(self.run_id, self.step, event, **data)

    async def call(self, make_coro, timeout, what):
        while True:
            try:
                async with asyncio.timeout(timeout):
                    return await make_coro()
            except Exception as error:
                reason = "timeout" if isinstance(error, TimeoutError) else repr(error)
                self.audit("call_failed", what=what, reason=reason, retries_left=self.retries_left)
                if self.retries_left == 0:
                    raise RuntimeError(f"{what} failed and the retry budget is used up: {reason}")
                self.retries_left -= 1
                await asyncio.sleep(1)

    async def run_tool(self, call):
        name, args = call["name"], call["args"]
        if name not in self.tools:
            return f"Error: unknown tool '{name}'. Available: {list(self.tools)}"
        self.audit("tool_start", tool=name, args=args)
        try:
            text = str(await self.call(lambda: self.tools[name].ainvoke(args), TOOL_TIMEOUT + 10, f"tool {name}"))
        except Exception as error:
            text = f"Error: {error}"
        text = text[:MAX_RESULT_CHARS]
        self.audit("tool_end", tool=name, ok=not text.startswith("Error"), result=text[:300])
        print(f"   [in sandbox] {name}({args}) -> {text[:150]!r}")
        return text

    async def agent_loop(self, question):
        messages = [
            SystemMessage("You are a company assistant. For policy questions, call search_documents, then "
                          "answer ONLY from the returned chunks and cite their ids, e.g. [travel_policy#1]. "
                          "If no chunk answers the question, say you could not find it in the documents. "
                          "Use multiply for arithmetic and run_in_sandbox for shell commands. Plain text only."),
            HumanMessage(question),
        ]
        while True:
            if KILL_SWITCH.exists():
                raise KillSwitchPulled()
            if self.step >= self.max_steps:
                return self.finish("step_limit", f"Stopped: reached the limit of {self.max_steps} steps.")
            self.step = Sandbox.current_step = self.step + 1
            self.audit("step_start", messages=len(messages))
            reply = await self.call(lambda: self.model.ainvoke(messages), MODEL_TIMEOUT, "model")
            messages.append(reply)
            requested = [c["name"] for c in reply.tool_calls]
            self.audit("model_reply", tool_calls=requested, text=str(reply.content)[:300])
            print(f"\n[step {self.step}] model asked for: {requested or 'nothing - final answer'}")
            if not reply.tool_calls:
                return self.finish("completed", reply.content)
            for call in reply.tool_calls:
                messages.append(ToolMessage(content=await self.run_tool(call), tool_call_id=call["id"]))
            self.audit("step_end")

    async def watch_kill_switch(self):
        while True:
            if KILL_SWITCH.exists():
                raise KillSwitchPulled()
            await asyncio.sleep(0.5)

    async def run(self, question):
        self.audit("run_start", question=question, sandbox=self.sandbox.name)
        print(f"Run {self.run_id}: {question}")
        outcome = None
        try:
            async with asyncio.TaskGroup() as tg:
                agent = tg.create_task(self.agent_loop(question))
                watcher = tg.create_task(self.watch_kill_switch())
                agent.add_done_callback(lambda _: watcher.cancel())
            outcome = agent.result()
        except* KillSwitchPulled:
            outcome = self.finish("killed", "Stopped by the kill switch (agent task cancelled).")
        except* Exception as group:
            outcome = self.finish("error", f"Stopped after an error: {group.exceptions[0]}")
        return outcome

    def finish(self, status, answer):
        self.audit("run_end", status=status, steps=self.step, retries_left=self.retries_left)
        return {"run_id": self.run_id, "status": status, "steps": self.step, "answer": answer}


async def main(args):
    run_id = uuid.uuid4().hex[:8]
    if KILL_SWITCH.exists():
        print("Kill switch is on (STOP file exists). Delete it to run.")
        return
    sandbox_class = OpenShellSandbox if args.sandbox == "openshell" else DockerSandbox
    async with sandbox_class(run_id) as sandbox:
        # Prove where the tools run: this command executes inside the container
        code, out, _ = await sandbox.exec(["sh", "-c", "echo host=$(hostname) user=$(whoami)"], timeout=30)
        print(f"Sandbox check: {out.strip()} (exit {code})")
        result = await AsyncHarness(run_id, sandbox, args.max_steps).run(args.question)

    print("\n========== RESULT ==========")
    print(f"status: {result['status']}   steps: {result['steps']}   run_id: {result['run_id']}")
    print(result["answer"])
    print(f"\nEvery sandbox command is logged in {AUDIT_LOG} (event 'sandbox_exec', run_id {run_id})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default=(
        "I'm staying 3 nights in Tokyo. What is the most I can claim for the hotel? "
        "Also save the answer to claim.txt in the sandbox and show the file."))
    parser.add_argument("--sandbox", choices=["openshell", "docker"], default="openshell")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    asyncio.run(main(parser.parse_args()))

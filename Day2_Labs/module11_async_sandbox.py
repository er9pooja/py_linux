"""Module 11 lab: the Module 10 harness, converted to async, with a disposable
NVIDIA OpenShell sandbox launched for every agent run.

What changes from Module 10:
  - async/await everywhere: model calls, tool calls and subprocesses
  - timeouts now CANCEL the work (asyncio), instead of leaving a thread running
  - structured concurrency: the agent and a kill-switch watcher run in a TaskGroup;
    pulling the kill switch cancels the agent immediately, even mid-call
  - one fresh OpenShell sandbox per run: created at the start, deleted at the end
    (and it deletes itself after SANDBOX_LIFETIME seconds if the harness crashes)

Needs: Python 3.11+, Docker running, the OpenShell CLI (https://docs.nvidia.com/openshell),
on Linux/macOS or Windows via WSL 2 (experimental). Files: common.py, rag_tool.py, .env

Run:
  python module11_async_sandbox.py                       # OpenShell sandbox per run
  python module11_async_sandbox.py --demo-kill 1         # kill switch cancels the run
  python module11_async_sandbox.py --sandbox tempdir     # no OpenShell: temp folder, NOT isolated
"""

import argparse
import asyncio
import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool

from common import get_llm
from rag_tool import ask_documents, get_chain, get_vector_db

# ---------------- harness limits ----------------
MAX_STEPS = 8
MODEL_TIMEOUT = 60          # seconds per model call
TOOL_TIMEOUT = 60           # seconds per tool call
SANDBOX_CMD_TIMEOUT = 30    # seconds per command inside the sandbox
SANDBOX_LIFETIME = 900      # the sandbox deletes itself after this, even if we crash
RETRY_BUDGET = 2
MAX_RESULT_CHARS = 2000
KILL_SWITCH = Path("STOP")
AUDIT_LOG = Path("audit.jsonl")
POLICY_FILE = Path("sandbox_policy.yaml")

# OpenShell policy: small filesystem, non-root user, and NO network_policies,
# so all outbound network traffic from the sandbox is denied.
POLICY_YAML = """\
version: 1
filesystem_policy:
  include_workdir: true
  read_only: [/usr, /lib, /proc, /dev/urandom, /etc, /var/log]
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


# ---------------- async subprocess with a real timeout ----------------
async def run_cmd(*args, timeout, shell_command=None, cwd=None):
    """Run a command without blocking the event loop. Returns (exit_code, stdout, stderr)."""
    if shell_command is not None:
        proc = await asyncio.create_subprocess_shell(
            shell_command, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    else:
        proc = await asyncio.create_subprocess_exec(
            *args, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        async with asyncio.timeout(timeout):
            out, err = await proc.communicate()
    except TimeoutError:
        proc.kill()                      # unlike a thread, a process CAN be killed
        await proc.wait()
        return 124, "", f"timed out after {timeout}s"
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


# ---------------- sandboxes: one per agent run ----------------
class OpenShellSandbox:
    """A disposable NVIDIA OpenShell sandbox, used with `async with`."""
    shell = "Linux sh"

    def __init__(self, run_id):
        self.run_id = run_id
        self.name = f"agent-{run_id}"

    async def __aenter__(self):
        if shutil.which("openshell") is None:
            raise RuntimeError("openshell CLI not found. Install it, or use --sandbox tempdir.")
        POLICY_FILE.write_text(POLICY_YAML)
        cmd = ["openshell", "sandbox", "create", "--name", self.name,
               "--from", "agent-tools:latest",                # image with the 'sandbox' user the policy needs
               "--policy", str(POLICY_FILE), "--no-auto-providers",
               "--detach", "--no-keep",                      # gone when the main process ends
               "--", "sleep", str(SANDBOX_LIFETIME)]         # main process = lifetime timer
        print(f"Creating sandbox {self.name} ...")
        code, out, err = await run_cmd(*cmd, timeout=300)
        audit(self.run_id, 0, "sandbox_create", sandbox=self.name, exit_code=code, stderr=err[-300:])
        if code != 0:
            raise RuntimeError(f"openshell sandbox create failed ({code}): {err.strip() or out.strip()}")
        return self

    async def exec(self, command):
        return await run_cmd(
            "openshell", "sandbox", "exec", "-n", self.name, "--timeout", str(SANDBOX_CMD_TIMEOUT),
            "--", "sh", "-c", command, timeout=SANDBOX_CMD_TIMEOUT + 15)

    async def __aexit__(self, *exc):
        code, _, err = await run_cmd("openshell", "sandbox", "delete", self.name, timeout=120)
        audit(self.run_id, -1, "sandbox_delete", sandbox=self.name, exit_code=code, stderr=err[-300:])
        print(f"Deleted sandbox {self.name} (exit code {code})")


class TempDirSandbox:
    """Fallback for practising the async flow without OpenShell.
    NOT a security boundary: commands run on your own machine, in a temp folder."""
    shell = "Windows cmd" if os.name == "nt" else "Linux sh"

    def __init__(self, run_id):
        self.run_id = run_id
        self.name = f"tempdir-{run_id}"

    async def __aenter__(self):
        self.dir = tempfile.mkdtemp(prefix=f"agent-{self.run_id}-")
        audit(self.run_id, 0, "sandbox_create", sandbox=self.name, path=self.dir, isolated=False)
        print(f"Created temp folder {self.dir} (NOT isolated)")
        return self

    async def exec(self, command):
        return await run_cmd(shell_command=command, cwd=self.dir, timeout=SANDBOX_CMD_TIMEOUT)

    async def __aexit__(self, *exc):
        shutil.rmtree(self.dir, ignore_errors=True)
        audit(self.run_id, -1, "sandbox_delete", sandbox=self.name)
        print(f"Deleted temp folder {self.dir}")


# ---------------- tools ----------------
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return a * b


def make_sandbox_tool(sandbox):
    """A tool bound to THIS run's sandbox."""
    async def run_in_sandbox(command: str) -> str:
        code, out, err = await sandbox.exec(command)
        return f"exit_code: {code}\nstdout: {out.strip()}\nstderr: {err.strip()}"

    return StructuredTool.from_function(
        coroutine=run_in_sandbox, name="run_in_sandbox",
        description=(f"Run a shell command ({sandbox.shell}) inside this run's disposable sandbox, "
                     "in its working directory. Returns exit code, stdout and stderr. "
                     "The sandbox has no network access."))


class KillSwitchPulled(Exception):
    pass


# ---------------- the async harness ----------------
class AsyncHarness:
    def __init__(self, run_id, sandbox, max_steps=MAX_STEPS, demo_kill_after=None):
        self.run_id, self.sandbox = run_id, sandbox
        self.max_steps, self.demo_kill_after = max_steps, demo_kill_after
        self.step, self.retries_left = 0, RETRY_BUDGET
        tools = [ask_documents, multiply, make_sandbox_tool(sandbox)]
        self.tools = {t.name: t for t in tools}                    # tool registry
        self.model = get_llm().bind_tools(tools)

    def audit(self, event, **data):
        audit(self.run_id, self.step, event, **data)

    async def call(self, make_coro, timeout, what):
        """Timeout + shared retry budget. On timeout the coroutine is cancelled."""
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
            text = str(await self.call(lambda: self.tools[name].ainvoke(args), TOOL_TIMEOUT, f"tool {name}"))
            if not text.strip():
                text = "Error: the tool returned an empty result."
        except Exception as error:
            text = f"Error: {error}"
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
        self.audit("tool_end", tool=name, ok=not text.startswith("Error"), result=text[:200])
        print(f"   tool {name}({args}) -> {text[:120]!r}")
        return text

    async def agent_loop(self, question):
        messages = [
            SystemMessage("You are a company assistant. Use ask_documents for policy questions, "
                          "multiply for arithmetic and run_in_sandbox for shell commands. "
                          "Never invent policy details. Answer in plain text."),
            HumanMessage(question),
        ]
        while True:
            if KILL_SWITCH.exists():                     # checked before every step ...
                raise KillSwitchPulled()
            if self.step >= self.max_steps:
                return self.finish("step_limit", f"Stopped: reached the limit of {self.max_steps} steps.")
            self.step += 1
            self.audit("step_start", messages=len(messages))
            reply = await self.call(lambda: self.model.ainvoke(messages), MODEL_TIMEOUT, "model")
            messages.append(reply)
            requested = [c["name"] for c in reply.tool_calls]
            self.audit("model_reply", tool_calls=requested, text=str(reply.content)[:200])
            print(f"\n[step {self.step}] model asked for: {requested or 'nothing - final answer'}")
            if not reply.tool_calls:
                return self.finish("completed", reply.content)

            for call in reply.tool_calls:
                result = await self.run_tool(call)
                messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
            self.audit("step_end")
            if self.demo_kill_after == self.step:
                KILL_SWITCH.touch()
                print("   (demo) operator created the STOP file")

    async def watch_kill_switch(self):
        # ... and watched every 0.5 s, so it can also cancel a step that is in progress
        while True:
            if KILL_SWITCH.exists():
                raise KillSwitchPulled()
            await asyncio.sleep(0.5)

    async def run(self, question):
        self.audit("run_start", question=question, sandbox=self.sandbox.name, max_steps=self.max_steps)
        print(f"Run {self.run_id}: {question}")
        outcome = None
        try:
            # Structured concurrency: if the watcher raises, the TaskGroup cancels the agent.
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

    print("Warming up: loading embedding model and index ...")
    await asyncio.to_thread(get_vector_db)          # slow start-up work, off the event loop
    get_chain()

    sandbox_class = OpenShellSandbox if args.sandbox == "openshell" else TempDirSandbox
    async with sandbox_class(run_id) as sandbox:    # created here, always deleted on exit
        result = await AsyncHarness(run_id, sandbox, args.max_steps, args.demo_kill).run(args.question)

    print("\n========== RESULT ==========")
    print(f"status: {result['status']}   steps: {result['steps']}   run_id: {result['run_id']}")
    print(result["answer"])
    print(f"\nAudit trail: {AUDIT_LOG} (filter by run_id {run_id})")
    if KILL_SWITCH.exists():
        print(f"Note: {KILL_SWITCH} file exists - delete it before the next run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default=(
        "Work out the most I can claim for 3 nights in Tokyo, then write that number to a file "
        "called claim.txt in the sandbox and show me the file's contents."))
    parser.add_argument("--sandbox", choices=["openshell", "tempdir"], default="openshell")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--demo-kill", type=int, help="create the STOP file after this step")
    asyncio.run(main(parser.parse_args()))

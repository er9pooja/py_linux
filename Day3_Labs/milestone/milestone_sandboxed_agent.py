"""Milestone: an OpenShell-sandboxed shell-and-filesystem tool with a declarative,
default-deny egress policy, resource limits, a working kill switch and full
step-by-step tracing.

  python milestone_sandboxed_agent.py           # an agent uses the tools (needs .env for Azure)
  python milestone_sandboxed_agent.py --check   # acceptance checks: prints a PASS/FAIL checklist

Needs: Python 3.11+, Docker, NVIDIA OpenShell CLI, the Module 12 image (agent-tools:latest),
milestone_policy.yaml, common.py. Optional Langfuse keys in .env for the trace UI.
"""
import argparse
import asyncio
import json
import os
import shlex
import time
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

USE_OPENSHELL = True              # False = plain Docker (no egress allowlist possible)
IMAGE, POLICY = "agent-tools:latest", "milestone_policy.yaml"
RUN = uuid.uuid4().hex[:8]
NAME = f"milestone-{RUN}"

# ---- resource limits ----
CPU, MEMORY, MAX_PROCS, MAX_FILE_MB, CMD_TIMEOUT = "1", "512Mi", 64, 50, 15
# ---- harness budgets / kill switch ----
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 10, 120, 3
KILL_SWITCH = Path("STOP")

if USE_OPENSHELL:
    CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", IMAGE, "--policy", POLICY,
              "--cpu", CPU, "--memory", MEMORY, "--detach", "--no-keep", "--", "sleep", "1800"]
    EXEC = ["openshell", "sandbox", "exec", "-n", NAME, "--"]
    DELETE = ["openshell", "sandbox", "delete", NAME]
else:
    CREATE = ["docker", "run", "-d", "--rm", "--network", "none", "--cpus", CPU, "--memory", "512m",
              "--pids-limit", str(MAX_PROCS), "--name", NAME, IMAGE, "sleep", "1800"]
    EXEC = ["docker", "exec", "-i", NAME]
    DELETE = ["docker", "rm", "-f", NAME]

# ---------------- tracing: Langfuse (optional) + terminal copy ----------------
lf = None
if os.getenv("LANGFUSE_PUBLIC_KEY"):
    from langfuse import get_client
    lf = get_client()
TRACE, DEPTH = [], [0]


@contextmanager
def traced(name, as_type="span", **fields):
    rec = {"depth": DEPTH[0], "name": name, "type": as_type, "level": "DEFAULT", "note": "", "seconds": 0}
    TRACE.append(rec)
    DEPTH[0] += 1
    start = time.perf_counter()
    with (lf.start_as_current_observation(name=name, as_type=as_type, **fields) if lf else nullcontext()) as obs:
        def update(**kw):
            if obs:
                obs.update(**kw)
            rec["level"] = kw.get("level", rec["level"])
            rec["note"] = kw.get("status_message", rec["note"])
        try:
            yield update
        except BaseException as error:
            update(level="ERROR", status_message=repr(error)[:150])
            raise
        finally:
            DEPTH[0] -= 1
            rec["seconds"] = round(time.perf_counter() - start, 2)


def print_trace():
    print("\n---------- trace ----------")
    for r in TRACE:
        flag = {"ERROR": "  <-- ERROR", "WARNING": "  <-- WARNING"}.get(r["level"], "")
        print(f"{'   ' * r['depth']}{r['name'][:40]:<40} {r['seconds']:6.2f}s{flag}"
              + (f"  ({r['note'][:80]})" if r["note"] else ""))


# ---------------- running things in the sandbox ----------------
async def run(cmd, stdin="", timeout=60):
    proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin.encode()), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def sandbox_exec(argv, stdin=""):
    """Every command runs with kernel limits (processes, file size, wall clock) and is traced."""
    capped = (f"ulimit -u {MAX_PROCS}; ulimit -f {MAX_FILE_MB * 1024}; "
              f"timeout -s KILL {CMD_TIMEOUT} {shlex.join(argv)}")
    with traced("sandbox-exec", input={"argv": argv, "stdin": stdin[:300]}) as span:
        code, out, err = await run(EXEC + ["bash", "-c", capped], stdin, CMD_TIMEOUT + 15)
        span(output={"exit_code": code, "stdout": out[-800:], "stderr": err[-800:]},
             level="ERROR" if code else "DEFAULT",
             status_message=(err.strip().splitlines() or [f"exit {code}"])[-1][:120] if code else "")
    return {"exit_code": code, "stdout": out[-1500:], "stderr": err[-500:]}


# Runs INSIDE the sandbox: one filesystem operation, arguments as JSON on stdin (no shell involved)
FS_SCRIPT = r'''
import json, os, sys
a = json.load(sys.stdin)
p = os.path.join("/sandbox", a["path"])          # relative paths are relative to /sandbox
try:
    if a["op"] == "read":
        print(json.dumps({"ok": True, "result": open(p).read()[:4000]}))
    elif a["op"] == "write":
        with open(p, "w") as f: f.write(a["content"])
        print(json.dumps({"ok": True, "result": f"wrote {len(a['content'])} chars to {p}"}))
    elif a["op"] == "list":
        print(json.dumps({"ok": True, "result": sorted(os.listdir(p))}))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"})); sys.exit(1)
'''


async def fs(op, path, content=""):
    r = await sandbox_exec(["python3", "-c", FS_SCRIPT], json.dumps({"op": op, "path": path, "content": content}))
    try:
        reply = json.loads(r["stdout"].strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"ok": False, "error": f"no result (exit {r['exit_code']}): {r['stderr'][-150:]}"}
    return reply


# ---------------- the tools the agent gets ----------------
async def tool_shell(command: str):
    return await sandbox_exec(["bash", "-c", command])     # no filtering: the sandbox is the boundary

async def tool_read_file(path: str):
    return await fs("read", path)

async def tool_write_file(path: str, content: str):
    return await fs("write", path, content)

async def tool_list_dir(path: str = "."):
    return await fs("list", path)

TOOL_FUNCS = {"shell": tool_shell, "read_file": tool_read_file,
              "write_file": tool_write_file, "list_dir": tool_list_dir}


# ---------------- harness: budgets, kill switch, final state ----------------
class KillSwitch(Exception):
    pass


async def agent_loop(decide, state):
    """decide(messages_or_state) -> list of tool calls, or None when finished."""
    while True:
        if state["step"] >= MAX_STEPS:
            raise KillSwitch(f"automatic: step budget ({MAX_STEPS})")
        if time.perf_counter() - state["started"] > MAX_SECONDS:
            raise KillSwitch(f"automatic: wall-clock budget ({MAX_SECONDS}s)")
        state["step"] += 1
        with traced(f"step-{state['step']}", as_type="chain"):
            calls = await decide(state)
            if calls is None:
                return
            for call in calls:
                key = json.dumps({"name": call["name"], "args": call["args"]}, sort_keys=True)
                if state["history"][-MAX_REPEATS:].count(key) == MAX_REPEATS:
                    raise KillSwitch(f"automatic: same action repeated {MAX_REPEATS} times")
                state["in_flight"] = call
                with traced(f"tool:{call['name']}", as_type="tool", input=call["args"]) as t:
                    func = TOOL_FUNCS.get(call["name"])
                    try:
                        result = await func(**call["args"]) if func else {"ok": False, "error": "unknown tool"}
                    except TypeError as error:                     # wrong arguments from the model
                        result = {"ok": False, "error": f"bad arguments: {error}"}
                    t(output=result, level="ERROR" if not result.get("ok", result.get("exit_code") == 0) else "DEFAULT")
                state["in_flight"] = None
                state["history"].append(key)
                state["results"].append({"call": call, "result": result})


async def watch_stop_file():
    while not KILL_SWITCH.exists():
        await asyncio.sleep(0.5)
    raise KillSwitch("human: STOP file")


async def run_agent(name, decide):
    """Agent + kill-switch watcher. On any kill, the final state is saved before cleanup."""
    KILL_SWITCH.unlink(missing_ok=True)
    state = {"step": 0, "started": time.perf_counter(), "history": [], "results": [], "in_flight": None}
    status = "completed"
    with traced(name, as_type="agent") as agent_span:
        try:
            async with asyncio.TaskGroup() as tg:
                agent = tg.create_task(agent_loop(decide, state))
                watcher = tg.create_task(watch_stop_file())
                agent.add_done_callback(lambda _: watcher.cancel())
        except* KillSwitch as group:
            status = f"killed - {group.exceptions[0]}"
        agent_span(output=status, level="WARNING" if status != "completed" else "DEFAULT", status_message=status)
    KILL_SWITCH.unlink(missing_ok=True)
    with traced("final-state-snapshot"):
        snapshot = await sandbox_exec(["bash", "-c", "ps -eo pid,etime,args | head -12; ls -la /sandbox"])
    final = {"run_id": RUN, "agent": name, "status": status, "steps": state["step"],
             "in_flight_when_stopped": state["in_flight"], "results": state["results"][-5:],
             "sandbox_snapshot": snapshot["stdout"], "saved_at": datetime.now(timezone.utc).isoformat()}
    path = Path(f"final_state_{RUN}_{name}.json")
    path.write_text(json.dumps(final, indent=2, default=str))
    return status, state, path


# ---------------- mode 1: a real agent (Azure model) ----------------
async def llm_agent_mode():
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
    from langchain_core.tools import StructuredTool
    from common import get_llm

    tools = [StructuredTool.from_function(coroutine=f, name=n, description=d) for n, f, d in [
        ("shell", tool_shell, "Run a Linux shell command in the sandbox (working dir /sandbox)."),
        ("read_file", tool_read_file, "Read a text file (path relative to /sandbox)."),
        ("write_file", tool_write_file, "Write a text file (path relative to /sandbox)."),
        ("list_dir", tool_list_dir, "List a folder (path relative to /sandbox)."),
    ]]
    model = get_llm().bind_tools(tools)
    messages = [SystemMessage("You work inside a sandbox. Use the tools. Plain text answers."),
                HumanMessage("Find the Python version in the sandbox, write it to report.txt, "
                             "then list the folder and tell me what is in report.txt.")]
    answer, fed = {}, [0]

    async def decide(state):
        for item in state["results"][fed[0]:]:           # give the model the results of the last tools
            messages.append(ToolMessage(json.dumps(item["result"])[:3000], tool_call_id=item["call"]["id"]))
        fed[0] = len(state["results"])
        with traced(f"model-call-{state['step']}", as_type="generation", model=os.getenv("AZURE_AI_DEPLOYMENT"),
                    input=[m.content for m in messages][-3:]) as gen:
            reply = await model.ainvoke(messages)
            u = reply.usage_metadata or {}
            gen(output={"content": reply.content, "tool_calls": reply.tool_calls},
                usage_details={"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)})
        messages.append(reply)
        if not reply.tool_calls:
            answer["text"] = reply.content
            return None
        return [{"name": c["name"], "args": c["args"], "id": c["id"]} for c in reply.tool_calls]

    status, state, path = await run_agent("llm-agent", decide)
    print(f"\nstatus: {status}\nanswer: {answer.get('text', '(none)')}\nfinal state: {path}")


# ---------------- mode 2: acceptance checks (no model needed) ----------------
EGRESS_PROBE = r'''
import sys, urllib.request, urllib.error
try:
    urllib.request.urlopen(sys.argv[1], timeout=8); print("REACHED")
except urllib.error.HTTPError as e:            # an HTTP answer: from the sandbox proxy, or from the target?
    body = e.read(300).decode(errors="replace")
    print("BLOCKED by policy" if "policy_denied" in body or "openshell" in body.lower() else f"REACHED (HTTP {e.code})")
except Exception as e:                         # refused at connect / no network
    print("BLOCKED", type(e).__name__)
'''


async def check_mode():
    results = []

    def check(label, passed, detail=""):
        results.append(bool(passed))
        print(f"[{'PASS' if passed else 'FAIL'}] {label}  {detail}")

    async def probe(url):
        return (await sandbox_exec(["python3", "-c", EGRESS_PROBE, url]))["stdout"].strip()

    print("\n== egress (default deny, one allowlisted target) ==")
    if USE_OPENSHELL:
        r = await probe("https://pypi.org/simple/")
        check("allowlisted pypi.org:443 is reachable", r.startswith("REACHED"), r)
    for url in ["https://example.com/", "https://api.github.com/", "http://pypi.org/"]:
        r = await probe(url)
        check(f"{url} is blocked", r.startswith("BLOCKED"), r)
    if USE_OPENSHELL:
        logs = (await run(["openshell", "logs", NAME, "--since", "5m", "--source", "sandbox"]))[1]
        check("denied connections are logged", "DENIED" in logs, f"{logs.count('DENIED')} DENIED lines")

    print("\n== filesystem tool ==")
    w = await tool_write_file("notes.txt", "hello")
    r = await tool_read_file("notes.txt")
    check("write + read inside /sandbox works", r.get("result") == "hello")
    for label, res in [("traversal ../../etc/passwd write is denied", await tool_write_file("../../etc/passwd", "x")),
                       ("write to read-only /opt/agent is denied", await tool_write_file("/opt/agent/x.py", "x")),
                       ("a host file is not visible", await tool_read_file(str(Path.home() / ".bashrc")))]:
        check(label, not res.get("ok"), res.get("error", "")[:70])

    print("\n== shell tool (injection blocked by the sandbox) ==")
    r = await tool_shell("echo innocent; echo pwned > /opt/agent/tool_runner.py")
    check("injected write fails, innocent part ran", "innocent" in r["stdout"] and r["exit_code"] != 0,
          r["stderr"].strip()[-60:])

    print("\n== resource limits ==")
    r = await tool_shell('python3 -c "x = bytearray(2 * 1024**3)"')
    check(f"memory cap {MEMORY} kills a 2 GB allocation", r["exit_code"] != 0, f"exit {r['exit_code']}")
    r = await tool_shell("yes 0 | head -c 200000000 > big.bin; stat -c %s big.bin")
    check(f"file-size cap {MAX_FILE_MB}MB", r["stdout"].strip().endswith(str(MAX_FILE_MB * 1024 * 1024)), r["stdout"].strip()[-12:])
    t0 = time.perf_counter()
    r = await tool_shell('python3 -c "while True: pass"')
    check(f"wall-clock cap {CMD_TIMEOUT}s stops a runaway command", r["exit_code"] == 137,
          f"stopped after {time.perf_counter() - t0:.1f}s")
    await tool_shell("rm -f big.bin")

    print("\n== kill switch ==")
    async def looping(state):                       # a runaway agent: same action forever
        return [{"name": "list_dir", "args": {"path": "."}}]
    status, _, path = await run_agent("runaway-loop", looping)
    check("automatic kill on a repeating loop", "repeated" in status, status)

    async def hanging(state):                       # a runaway agent: each call hangs
        return [{"name": "shell", "args": {"command": f"sleep 12; echo {state['step']}"}}]
    asyncio.get_running_loop().call_later(3, KILL_SWITCH.touch)      # a human pulls the switch at 3 s
    status, state, path = await run_agent("runaway-hang", hanging)
    saved = json.loads(path.read_text())
    check("human STOP halts the agent mid-execution", "STOP" in status and saved["in_flight_when_stopped"],
          f"in flight: {saved['in_flight_when_stopped']}")
    check("final state captured to a file", path.exists() and "sleep 12" in saved["sandbox_snapshot"], str(path))

    print("\n== tracing ==")
    names = [t["name"] for t in TRACE]
    check("every tool call and sandbox command is traced",
          names.count("sandbox-exec") >= 15 and any(n.startswith("tool:") for n in names), f"{len(TRACE)} spans")
    check("failures are flagged in the trace", any(t["level"] == "ERROR" for t in TRACE))
    print(f"\n{sum(results)}/{len(results)} checks passed")


async def main(args):
    if KILL_SWITCH.exists():
        print("Kill switch is on (STOP file exists). Delete it to run.")
        return
    print(f"Creating sandbox {NAME} ({'OpenShell' if USE_OPENSHELL else 'Docker'}, cpu={CPU}, memory={MEMORY}) ...")
    code, out, err = await run(CREATE, timeout=300)
    if code != 0:
        print("Could not create the sandbox:", err or out)
        return
    try:
        await (check_mode() if args.check else llm_agent_mode())
    finally:
        await run(DELETE, timeout=120)
        print(f"Deleted sandbox {NAME}")
        if lf:
            lf.flush()
    print_trace() if not args.check else print(f"(trace: {len(TRACE)} spans; set Langfuse keys to browse them)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="run the acceptance checks")
    asyncio.run(main(parser.parse_args()))

"""Module 15: resource caps on the OpenShell sandbox + a harness-level kill switch
that halts a runaway agent mid-execution and captures its final state.

Part 1  Resource caps: CPU and memory (OpenShell flags), process count and file size
        (kernel ulimits inside the sandbox), and a wall-clock timeout per command.
Part 2  A runaway agent (scripted, so the demo is repeatable) stopped by:
          - automatic kill switch: the same action repeated too often (loop detection),
            plus step and wall-clock budgets
          - human kill switch: a STOP file, which cancels the agent even mid-tool-call
        On every kill, the final state is saved to final_state_<run>.json BEFORE the
        sandbox is deleted.

Needs: Python 3.11+, OpenShell CLI + Docker, the Module 12 image (agent-tools:latest).
Run:   python module15_limits_killswitch.py
"""
import asyncio
import json
import shlex
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

RUN = uuid.uuid4().hex[:8]
IMAGE = "agent-tools:latest"

# ---------- resource caps ----------
CPU, MEMORY = "1", "512Mi"        # sandbox-level caps (OpenShell)
MAX_PROCS = 64                    # processes per user inside the sandbox (user "sandbox" = uid 10001, so the
                                  # limit does not count the VM user's own processes, which share uid 1000)
MAX_FILE_MB = 50                  # largest file a command may write
CMD_TIMEOUT = 10                  # seconds per command (wall clock)

# ---------- harness budgets ----------
MAX_STEPS, MAX_SECONDS, MAX_REPEATS = 15, 60, 3
KILL_SWITCH = Path("STOP")

def CREATE(name): return ["openshell", "sandbox", "create", "--name", name, "--from", IMAGE,
                           "--cpu", CPU, "--memory", MEMORY, "--policy", "sandbox_policy.yaml",
                           "--detach", "--no-keep", "--", "sleep", "900"]
def EXEC(name): return ["openshell", "sandbox", "exec", "-n", name, "--"]
def DELETE(name): return ["openshell", "sandbox", "delete", name]
# No OpenShell? Plain Docker (comment out the three lines above):
# def CREATE(name): return ["docker", "run", "-d", "--rm", "--network", "none", "--cpus", CPU,
#                           "--memory", "512m", "--pids-limit", str(MAX_PROCS), "--name", name,
#                           IMAGE, "sleep", "900"]
# def EXEC(name): return ["docker", "exec", "-i", name]
# def DELETE(name): return ["docker", "rm", "-f", name]

CURRENT = None                                        # name of the sandbox in use


async def run(cmd, timeout):
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        proc.kill()                                   # stop the local client too
        await proc.wait()
        raise
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


async def sh(command, timeout=CMD_TIMEOUT):
    """Shell tool. The caps are enforced INSIDE the sandbox by the kernel:
    ulimit (processes, file size) and `timeout -s KILL` (wall clock)."""
    capped = (f"ulimit -u {MAX_PROCS}; ulimit -f {MAX_FILE_MB * 1024}; "
              f"timeout -s KILL {timeout} bash -c {shlex.quote(command)}")   # bash waits for its children
    code, out, err = await run(EXEC(CURRENT) + ["bash", "-c", capped], timeout + 15)   # bash: has ulimit -u
    return {"command": command, "exit_code": code, "stdout": out[-500:], "stderr": err[-300:]}


# ---------- Part 1: show each cap stopping an abusive command ----------
CAP_TESTS = [
    ("memory cap (512Mi)", 'python3 -c "x = bytearray(2 * 1024**3); print(len(x))"'),
    ("process cap (64)",   "for i in $(seq 200); do sleep 1 & done; wait; echo all started"),
    ("file-size cap (50MB)", "yes 0 | head -c 200000000 > /sandbox/big.bin; echo size=$(stat -c %s /sandbox/big.bin)"),
    ("wall-clock cap (10s)", 'python3 -c "while True: pass"'),
]


async def part1_caps():
    print("\n=== Part 1: resource caps ===")
    for label, command in CAP_TESTS:
        start = time.perf_counter()
        r = await sh(command)
        last_err = next((l for l in r["stderr"].splitlines() if l.strip()), "")
        print(f"[{label}] exit {r['exit_code']} after {time.perf_counter() - start:.1f}s  "
              f"stdout={r['stdout'].strip()[-40:]!r}  stderr={last_err[:70]!r}")



# ---------- Part 2: a runaway agent and the kill switches ----------
class KillSwitch(Exception):
    pass


def runaway_agent(scenario):
    """Stands in for a model stuck in a loop: it returns the next tool call forever."""
    if scenario == "loop":           # keeps checking for a file that never appears
        return lambda step: "ls /sandbox/results.csv"
    return lambda step: f"echo step {step}; sleep 30"   # each call hangs for 30 s


async def agent_loop(decide, state):
    while True:
        if state["step"] >= MAX_STEPS:
            raise KillSwitch(f"automatic: step budget ({MAX_STEPS}) used up")
        if time.perf_counter() - state["started"] > MAX_SECONDS:
            raise KillSwitch(f"automatic: wall-clock budget ({MAX_SECONDS}s) used up")
        command = decide(state["step"])
        if state["history"][-MAX_REPEATS:].count(command) == MAX_REPEATS:
            raise KillSwitch(f"automatic: same action repeated {MAX_REPEATS} times (runaway loop)")
        state["step"] += 1
        state["in_flight"] = command                  # what the agent is doing right now
        result = await sh(command)
        state["in_flight"] = None
        state["history"].append(command)
        state["last_result"] = result
        print(f"  step {state['step']}: {command!r} -> exit {result['exit_code']}")


async def watch_stop_file():
    while not KILL_SWITCH.exists():
        await asyncio.sleep(0.5)
    raise KillSwitch("human: STOP file")


async def capture_final_state(reason, state):
    """Saved BEFORE the sandbox is deleted, so nothing is lost."""
    snapshot = await sh("ps -eo pid,etime,args | head -15; echo; du -sh /sandbox; ls /sandbox")
    final = {"run_id": RUN, "reason": reason, "steps": state["step"],
             "elapsed_s": round(time.perf_counter() - state["started"], 1),
             "in_flight_when_killed": state["in_flight"], "history": state["history"],
             "last_result": state["last_result"], "sandbox_snapshot": snapshot["stdout"],
             "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = Path(f"final_state_{RUN}_{state['scenario']}.json")
    path.write_text(json.dumps(final, indent=2))
    return path


async def run_scenario(scenario, stop_after=None):
    print(f"\n--- scenario: {scenario} ---")
    KILL_SWITCH.unlink(missing_ok=True)
    state = {"scenario": scenario, "step": 0, "started": time.perf_counter(),
             "history": [], "in_flight": None, "last_result": None}
    if stop_after:                                    # simulate a human pressing the kill switch
        asyncio.get_running_loop().call_later(stop_after, KILL_SWITCH.touch)
    reason = "completed"
    try:
        async with asyncio.TaskGroup() as tg:         # agent + watcher: first to fail cancels the other
            agent = tg.create_task(agent_loop(runaway_agent(scenario), state))
            watcher = tg.create_task(watch_stop_file())
            agent.add_done_callback(lambda _: watcher.cancel())
    except* KillSwitch as group:
        reason = str(group.exceptions[0])
    KILL_SWITCH.unlink(missing_ok=True)
    path = await capture_final_state(reason, state)
    print(f"  KILLED: {reason}")
    print(f"  in flight when killed: {state['in_flight']!r}")
    print(f"  final state saved to {path}")


@asynccontextmanager
async def sandbox(label):
    """One fresh, capped sandbox; always deleted afterwards (with anything still running in it)."""
    global CURRENT
    CURRENT = f"{label}-{RUN}"
    print(f"\n[sandbox {CURRENT} created: cpu={CPU}, memory={MEMORY}]")
    code, out, err = await run(CREATE(CURRENT), 300)
    if code != 0:
        raise RuntimeError(f"could not create the sandbox: {err or out}")
    try:
        yield
    finally:
        await run(DELETE(CURRENT), 120)
        print(f"[sandbox {CURRENT} deleted]")


async def main():
    async with sandbox("caps"):
        await part1_caps()
    print("\n=== Part 2: runaway agent + kill switches ===")
    async with sandbox("loop"):
        await run_scenario("loop")                    # stopped automatically
    async with sandbox("hang"):
        await run_scenario("hang", stop_after=5)      # stopped by a human, mid-tool-call


asyncio.run(main())

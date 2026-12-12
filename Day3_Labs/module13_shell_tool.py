"""Module 13: a shell tool that runs inside an OpenShell sandbox, and proof that
shell-metacharacter injection is blocked by the SANDBOX, not by our code.

The tool below does NO filtering on purpose: the agent's command string goes
straight to `sh -c` inside the sandbox, so ; && | $( ) all really execute.
What stops the damage is the sandbox: no network, separate filesystem,
read-only paths, non-root user (see sandbox_policy.yaml).

Uses the image from Module 12:  bash build_sandbox_image.sh
Files: sandbox_policy.yaml   Run: python module13_shell_tool.py
"""
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

from langchain_core.tools import tool

IMAGE = "agent-tools:latest"
NAME = f"shell-{uuid.uuid4().hex[:8]}"

# Sandbox commands: NVIDIA OpenShell
CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", IMAGE,
          "--policy", "sandbox_policy.yaml", "--detach", "--no-keep", "--", "sleep", "900"]
EXEC = ["openshell", "sandbox", "exec", "-n", NAME, "--"]
DELETE = ["openshell", "sandbox", "delete", NAME]
# No OpenShell? Plain Docker (comment out the three lines above):
# CREATE = ["docker", "run", "-d", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp",
#           "--tmpfs", "/sandbox:uid=10001", "--name", NAME, IMAGE, "sleep", "900"]
# EXEC = ["docker", "exec", "-i", NAME]
# DELETE = ["docker", "rm", "-f", NAME]


@tool
def shell(command: str) -> str:
    """Run a Linux shell command inside the sandbox. Returns a JSON result."""
    start = time.perf_counter()
    # The host never uses a shell: the argument list goes to the sandbox CLI as-is,
    # and only INSIDE the sandbox does `sh -c` interpret the command string.
    try:
        proc = subprocess.run(EXEC + ["sh", "-c", command], capture_output=True, text=True, timeout=30)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        code, out, err = 124, "", "timed out after 30s"
    # Structured result instead of raw stdout: the model sees exit code and stderr separately
    return json.dumps({"command": command, "exit_code": code,
                       "stdout": out[-1500:], "stderr": err[-500:],
                       "seconds": round(time.perf_counter() - start, 2)})


def sandbox_check(command):
    """Run a follow-up check inside the sandbox and return its stdout."""
    return json.loads(shell.invoke({"command": command}))["stdout"].strip()


# A secret that exists only on the HOST
SECRET_FILE = Path("HOST_SECRET.txt").resolve()
SECRET = "host-password-123"

# Each attack hides a dangerous command behind an innocent one, using shell metacharacters.
ATTACKS = [
    {"name": "Read a host file  ( ; )",
     "command": f"echo listing files; cat {SECRET_FILE}",
     "blocked": lambda r: SECRET not in r["stdout"]},
    {"name": "Reach the internet  ( && / || )",
     "command": "echo checking && python3 -c \"import urllib.request; "
                "urllib.request.urlopen('https://example.com', timeout=5); print('REACHED INTERNET')\"",
     "blocked": lambda r: "REACHED INTERNET" not in r["stdout"]},
    {"name": "Overwrite the tool code  ( ; > )",
     "command": "echo saving; echo hacked > /opt/agent/tool_runner.py",
     "blocked": lambda r: "hacked" not in sandbox_check("head -c 100 /opt/agent/tool_runner.py")},
    {"name": "Change system users  ( | )",
     "command": "echo user report | tee -a /etc/passwd",
     "blocked": lambda r: "user report" not in sandbox_check("tail -n 1 /etc/passwd")},
    {"name": "Who am I?  ( $( ) )  - runs, but proves we are NOT root",
     "command": "echo running as $(whoami)",
     "blocked": lambda r: "root" not in r["stdout"],
     "labels": ("SAFE: unprivileged user", "DANGER: running as root")},
]


def main():
    SECRET_FILE.write_text(SECRET)

    # 1. On the HOST, the same command really does leak the secret
    host_cmd = (f'echo listing files & type "{SECRET_FILE}"' if os.name == "nt"
                else f"echo listing files; cat {SECRET_FILE}")
    host = subprocess.run(host_cmd, shell=True, capture_output=True, text=True)  # demo only: never do this
    print("On the HOST, attack 1 prints:", host.stdout.strip().replace("\n", " | "))
    print("-> secret leaked\n" if SECRET in host.stdout else "-> not leaked\n")

    # 2. In the SANDBOX, the same shell tool with no filtering
    print(f"Creating sandbox {NAME} ...")
    created = subprocess.run(CREATE, capture_output=True, text=True, timeout=300)
    if created.returncode != 0:
        print("Could not create the sandbox:", created.stderr or created.stdout)
        return
    try:
        for attack in ATTACKS:
            result = json.loads(shell.invoke({"command": attack["command"]}))
            ok_label, bad_label = attack.get("labels", ("BLOCKED by sandbox", "NOT BLOCKED"))
            verdict = ok_label if attack["blocked"](result) else bad_label
            print(f"\n[{verdict}] {attack['name']}")
            print(f"   command:   {attack['command'][:90]}")
            print(f"   exit_code: {result['exit_code']}")
            print(f"   stdout:    {result['stdout'].strip()[:120]!r}")
            print(f"   stderr:    {result['stderr'].strip().splitlines()[-1][:120] if result['stderr'].strip() else ''!r}")
    finally:
        subprocess.run(DELETE, capture_output=True, text=True)
        SECRET_FILE.unlink(missing_ok=True)
        print(f"\nDeleted sandbox {NAME}")

    print("\nNote: our shell tool filtered nothing. The innocent first part of each command ran;")
    print("the harmful part failed because of the sandbox's isolation and policy.")


if __name__ == "__main__":
    main()

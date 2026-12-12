"""Module 14: an OpenShell policy that allows exactly ONE network target
(pypi.org:443, for Python only) and proof that everything else is blocked and logged.

Needs: Docker, the OpenShell CLI (Linux, or Windows via WSL 2), the Module 12 image
(bash build_sandbox_image.sh), and egress_policy.yaml.
Run:   python module14_egress.py
"""
import json
import subprocess
from urllib.parse import urlparse
import time
import uuid

IMAGE = "agent-tools:latest"
NAME = f"egress-{uuid.uuid4().hex[:8]}"

CREATE = ["openshell", "sandbox", "create", "--name", NAME, "--from", IMAGE,
          "--policy", "egress_policy.yaml", "--detach", "--no-keep", "--", "sleep", "900"]
EXEC = ["openshell", "sandbox", "exec", "-n", NAME, "--"]
LOGS = ["openshell", "logs", NAME, "--since", "5m", "--source", "sandbox"]
DELETE = ["openshell", "sandbox", "delete", NAME]

# Runs INSIDE the sandbox (sent on stdin): try one URL, print one JSON line.
PROBE = r'''
import json, sys, urllib.request, urllib.error
url = sys.argv[1]
try:
    with urllib.request.urlopen(url, timeout=10) as r:
        print(json.dumps({"reached": True, "detail": f"HTTP {r.status}"}))
except urllib.error.HTTPError as e:
    body = e.read(300).decode(errors="replace")
    if "policy_denied" in body or "openshell" in body.lower():   # the SANDBOX PROXY said no
        print(json.dumps({"reached": False, "detail": f"HTTP {e.code} from sandbox proxy: {body[:100]}"}))
    else:                                                          # the TARGET answered (404, 403 ...)
        print(json.dumps({"reached": True, "detail": f"HTTP {e.code} from target"}))
except Exception as e:                # refused by the sandbox proxy, DNS failure, timeout ...
    print(json.dumps({"reached": False, "detail": f"{type(e).__name__}: {e}"[:150]}))
'''

TESTS = [  # (url, should it be allowed?)
    ("https://pypi.org/simple/",            True),    # the one allowlisted target
    ("https://example.com/",                False),   # any other website
    ("https://api.github.com/zen",          False),   # a popular API
    ("https://files.pythonhosted.org/",     False),   # pip's download host: a different host!
    ("http://pypi.org/simple/",             False),   # right host, wrong port (80)
]


def probe(url):
    proc = subprocess.run(EXEC + ["python3", "-", url], input=PROBE,
                          capture_output=True, text=True, timeout=60)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"reached": False, "detail": f"no result (exit {proc.returncode}): {proc.stderr[-150:]}"}


def main():
    print(f"Creating sandbox {NAME} with egress_policy.yaml ...")
    created = subprocess.run(CREATE, capture_output=True, text=True, timeout=300)
    if created.returncode != 0:
        print("Could not create the sandbox:", created.stderr or created.stdout)
        return
    passed = 0
    try:
        # 1. Prove the policy: one target reachable, everything else blocked
        for url, should_allow in TESTS:
            result = probe(url)
            ok = result["reached"] == should_allow
            passed += ok
            label = "ALLOWED" if result["reached"] else "BLOCKED"
            print(f"[{'PASS' if ok else 'FAIL'}] {label:<8} {url:<36} {result['detail']}")

        # 2. Prove it is logged: OpenShell records every denied connection
        time.sleep(2)                                      # give the log a moment to flush
        logs = subprocess.run(LOGS, capture_output=True, text=True, timeout=60).stdout
        denied = [line for line in logs.splitlines() if "DENIED" in line]
        print(f"\nOpenShell deny log ({len(denied)} DENIED lines):")
        for line in denied:
            print("  " + line[:160])
        for url, should_allow in TESTS:
            if not should_allow:
                u = urlparse(url)
                target = f"{u.hostname}:{u.port or (443 if u.scheme == 'https' else 80)}"   # e.g. pypi.org:80
                print(f"  {'logged    ' if any(target in l for l in denied) else 'NOT logged'}  {target}")
    finally:
        subprocess.run(DELETE, capture_output=True, text=True)
        print(f"\nDeleted sandbox {NAME}")
    print(f"\n{passed}/{len(TESTS)} checks passed")


if __name__ == "__main__":
    main()

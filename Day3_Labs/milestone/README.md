# Milestone: sandboxed shell-and-filesystem agent

An agent with `shell`, `read_file`, `write_file` and `list_dir` tools. Every tool runs inside a
disposable NVIDIA OpenShell sandbox, never on the host.

## Files
| File | What it is |
|---|---|
| `milestone_sandboxed_agent.py` | harness, tools, kill switch, tracing; `--check` runs the acceptance checks |
| `milestone_policy.yaml` | declarative policy: default-deny egress + one allowlisted target, filesystem limits, non-root |
| `sandbox_image/` | the sandbox image from Module 12 (with `procps` for state snapshots) |
| `common.py` | Azure settings (from earlier labs) |

## Run
```bash
bash ../build_sandbox_image.sh
python milestone_sandboxed_agent.py --check      # evidence: PASS/FAIL checklist
python milestone_sandboxed_agent.py              # a real agent run, with the trace printed
```
Needs Docker + the OpenShell CLI (Linux, or Windows via WSL 2). Langfuse keys in `.env` are optional:
with them, every run also appears in Langfuse.

## Requirement -> where it is -> how it is proven
| Requirement | Where | Check (`--check`) |
|---|---|---|
| Shell tool in the sandbox | `tool_shell` -> `sandbox_exec` | injected write fails, innocent part runs |
| Filesystem tool in the sandbox | `tool_read_file` / `tool_write_file` / `tool_list_dir` -> `FS_SCRIPT` | read/write in /sandbox works; traversal, read-only path and host files denied |
| Default-deny egress, one allowlisted target | `milestone_policy.yaml` `network_policies` | pypi.org:443 reachable; other hosts and port 80 blocked; denials in `openshell logs` |
| Resource limits | `--cpu/--memory` on create; `ulimit` + `timeout` in `sandbox_exec` | 2 GB allocation killed; file stops at 50 MB; endless loop killed at 15 s |
| Working kill switch | `run_agent`: budgets, repeat detection, STOP-file watcher | runaway loop killed automatically; STOP halts a hanging tool call mid-execution |
| Final state captured | `run_agent` -> `final_state_<run>_<agent>.json` | file exists and shows the in-flight command still running |
| Step-by-step tracing | `traced()` around every step, model call, tool and sandbox command | every call traced; failures flagged ERROR |

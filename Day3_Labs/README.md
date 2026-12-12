# Day 3 labs: sandboxed tools, egress policy, limits, tracing, A2A

Before you start (once): the `agent-tools` image from Day 2 must be built with the new `tool_runner.py`:
```
cd ~/labs/Day3_Labs && bash build_sandbox_image.sh
```
Every session:
```
cd ~/labs/Day3_Labs && source ~/labs/.venv/bin/activate && cp -n ~/labs/.env . && openshell status
```

| Module | Run | What to look for |
|---|---|---|
| 13 Shell tool | `python module13_shell_tool.py` | Injection attempts (`;`, `&&`, `$(...)`, writing to /etc) are stopped by the SANDBOX, not by our code; the harmless part still runs |
| 14 Egress | `python module14_egress.py` | pypi.org:443 reachable; every other host and port 80 blocked; the denies shown from `openshell logs` |
| 15 Limits + kill switch | `python module15_limits_killswitch.py` | Memory hog killed, file-size limit, endless loop killed by timeout, STOP file halts a running agent, final state captured |
| 16 Tracing | `python module16_tracing.py --broken`, then `python module16_tracing.py` | The broken run fails: find the cause in the trace; the fixed run succeeds. Langfuse keys in `.env` are optional |
| Milestone | `cd milestone && python milestone_sandboxed_agent.py --check` | PASS/FAIL checklist: shell + filesystem tools in the sandbox, default-deny egress, limits, kill switch, tracing |
| 17 A2A | `cd module17_a2a && python a2a_requester.py` | Starts the worker process itself; signed Envelope, lifecycle states, replay rejected |
| 18 A2A bus | `cd module18_bus && python bus_planner.py` | Uses the Redis already running on the VM (do NOT start another one on 6379); tasks routed to three agents by capability |

Each `cd` into a subfolder needs `.env` there too for labs that call the model: `cp ~/labs/.env milestone/`.
If OpenShell is not available, each sandbox file has commented `docker` lines to swap in.

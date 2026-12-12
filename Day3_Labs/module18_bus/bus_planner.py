"""Module 18: the planner routes tasks to three agents over a Redis bus by declared capability.

Start Redis first:  docker run -d --name bus -p 6379:6379 redis:7-alpine
Run:                python bus_planner.py        (starts the three agent processes itself)
"""
import subprocess
import sys
import time
import uuid

from bus_common import (GROUP, KEYS, R, Envelope, TaskRequest, TaskState, discover,
                        publish, result_stream, task_stream)

ME = "planner"
MAX_QUEUE = 4                    # backpressure: never more than 4 waiting tasks per capability
TERMINAL = {"completed", "failed", "rejected"}


def queue_depth(capability):
    """Waiting + in-flight messages for a capability."""
    try:
        g = next(g for g in R.xinfo_groups(task_stream(capability)) if g["name"] == GROUP)
        return (g.get("lag") or 0) + g["pending"]
    except Exception:
        return 0


def route(skill, idempotency_key=None, **inputs):
    """Find a live agent that declares `skill`, respect backpressure, then publish."""
    providers = discover(skill)
    task_id = uuid.uuid4().hex
    if not providers:
        print(f"  {task_id[:8]} {skill:<11} REJECTED by router: no live agent declares '{skill}'")
        return None
    while queue_depth(skill) >= MAX_QUEUE:                       # backpressure
        print(f"  backpressure: '{skill}' queue is full ({queue_depth(skill)}/{MAX_QUEUE}), waiting ...")
        time.sleep(0.5)
    payload = TaskRequest(skill=skill, input=inputs).model_dump()
    if idempotency_key:
        payload["idempotency_key"] = idempotency_key
    env = Envelope(task_id=task_id, sender=ME, recipient=list(providers)[0], kind="task.propose",
                   state=TaskState.PROPOSED, payload=payload)
    publish(task_stream(skill), env, KEYS[ME])
    print(f"  {task_id[:8]} {skill:<11} -> bus (agents declaring it: {list(providers)})")
    return task_id


def collect(task_ids, timeout=30):
    """Read our result stream until every task has reached a final state."""
    pending, last_id, deadline = {t for t in task_ids if t}, "0", time.time() + timeout
    while pending and time.time() < deadline:
        for _, messages in R.xread({result_stream(ME): last_id}, block=500) or []:
            for last_id, fields in messages:
                env = Envelope.model_validate_json(fields["msg"])
                if env.task_id in pending and env.verify(KEYS[env.sender]):
                    if env.state.value in TERMINAL:
                        pending.discard(env.task_id)
                        info = env.payload["result"] if env.state.value == "completed" else env.payload["error"]
                        print(f"  {env.task_id[:8]} {env.state.value:<10} from {env.sender:<13} {info}")
    for t in pending:
        print(f"  {t[:8]} no answer within {timeout}s")


def main():
    for key in R.scan_iter("a2a:*"):                                # fresh demo
        R.delete(key)
    agents = [subprocess.Popen([sys.executable, "bus_agent.py", n])
              for n in ["math-agent", "text-agent", "policy-agent"]]
    try:
        while len(discover()) < 3:
            time.sleep(0.3)

        print("\n1) Discovery: who is on the bus, and what can they do?")
        for name, caps in discover().items():
            print(f"  {name:<13} {caps}")

        print("\n2) Routing by capability")
        collect([route("multiply", a=260, b=3), route("uppercase", text="hello bus"),
                 route("hotel_limit", city="Tokyo"), route("divide", a=1, b=0)])

        print("\n3) No agent declares the capability")
        route("translate", text="hello")

        print("\n4) Delivery guarantee: the agent crashes before acknowledging -> the bus redelivers")
        collect([route("word_count", text="at least once delivery", crash_times=1)])

        print("\n5) Idempotency key: the same request sent twice is only done once")
        collect([route("hotel_limit", idempotency_key="claim-42", city="London")])
        collect([route("hotel_limit", idempotency_key="claim-42", city="London")])

        print("\n6) Poison message: crashes every time -> dead-letter queue")
        collect([route("uppercase", text="poison", crash_times=99)], timeout=20)
        print(f"  dead-letter queue now holds {R.xlen('a2a:dead')} message(s)")

        print(f"\n7) Backpressure: 10 slow tasks, at most {MAX_QUEUE} queued at once")
        collect([route("multiply", a=i, b=10) for i in range(10)])
    finally:
        for p in agents:
            p.terminate()


if __name__ == "__main__":
    main()

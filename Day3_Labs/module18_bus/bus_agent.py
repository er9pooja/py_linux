"""Module 18: one agent process on the bus.  python bus_agent.py math-agent

It declares its capabilities, reads tasks for them from the bus, acknowledges each
message only after finishing it (so a crash means a retry), skips duplicates by
idempotency key, and sends messages that keep failing to the dead-letter stream.
"""
import sys
import time

from bus_common import (GROUP, KEYS, MAX_DELIVERIES, R, REDELIVER_AFTER_MS, Envelope, TaskRequest,
                        TaskState, TaskUpdate, heartbeat, publish, register, result_stream, task_stream)

AGENTS = {                                  # name -> declared capabilities
    "math-agent":   {"multiply": lambda a, b: (time.sleep(0.3), a * b)[1],
                     "divide":   lambda a, b: a / b},
    "text-agent":   {"uppercase":  lambda text: text.upper(),
                     "word_count": lambda text: len(text.split())},
    "policy-agent": {"hotel_limit": lambda city: 260 if city.lower() in {"tokyo", "london", "singapore"} else 180},
}
ME = sys.argv[1]
SKILLS = AGENTS[ME]


def reply(env, state, result=None, error=None):
    status = Envelope(task_id=env.task_id, sender=ME, recipient=env.sender, kind="task.status", state=state,
                      payload=TaskUpdate(result=result, error=error).model_dump())
    publish(result_stream(env.sender), status, KEYS[ME])


def process(stream, msg_id, fields, deliveries):
    env = Envelope.model_validate_json(fields["msg"])
    if not env.verify(KEYS.get(env.sender, b"")):                     # identity check
        R.xack(stream, GROUP, msg_id)
        return reply(env, TaskState.REJECTED, error="bad signature")
    req = TaskRequest(**env.payload)
    idem = env.payload.get("idempotency_key") or env.task_id

    if deliveries > MAX_DELIVERIES:                                    # poison message
        R.xadd("a2a:dead", {"msg": fields["msg"], "reason": f"crashed {MAX_DELIVERIES} times"})
        R.xack(stream, GROUP, msg_id)
        print(f"[{ME}] task {env.task_id[:8]} -> dead-letter after {MAX_DELIVERIES} attempts", flush=True)
        return reply(env, TaskState.FAILED, error="moved to dead-letter queue")

    cached = R.get(f"a2a:done:{idem}")                                 # idempotency
    if cached is not None:
        R.xack(stream, GROUP, msg_id)
        print(f"[{ME}] duplicate {idem}: returning stored result, not doing the work again", flush=True)
        return reply(env, TaskState.COMPLETED, result=f"{cached} (duplicate: stored result)")

    crash_times = req.input.pop("crash_times", 0)                      # demo: simulate a crash
    if deliveries <= crash_times:
        print(f"[{ME}] CRASH while handling task {env.task_id[:8]} (attempt {deliveries}); no ack", flush=True)
        return                                                         # not acknowledged -> redelivered

    reply(env, TaskState.IN_PROGRESS)
    try:
        result = SKILLS[req.skill](**req.input)
        R.set(f"a2a:done:{idem}", result, ex=3600)
        reply(env, TaskState.COMPLETED, result=f"{result} (by {ME}, attempt {deliveries})")
    except Exception as e:
        reply(env, TaskState.FAILED, error=f"{type(e).__name__}: {e}")
    R.xack(stream, GROUP, msg_id)                                      # ack ONLY after the work is done


def main():
    streams = {task_stream(c): ">" for c in SKILLS}
    for s in streams:
        try:
            R.xgroup_create(s, GROUP, id="0", mkstream=True)
        except Exception:
            pass                                                       # group already exists
    register(ME, list(SKILLS))
    print(f"[{ME}] on the bus, capabilities {list(SKILLS)}", flush=True)
    while True:
        heartbeat(ME)
        for s in streams:                                              # 1. retry stuck messages
            _, claimed, _ = R.xautoclaim(s, GROUP, ME, min_idle_time=REDELIVER_AFTER_MS, count=10)
            for msg_id, fields in claimed:
                info = R.xpending_range(s, GROUP, msg_id, msg_id, 1)
                process(s, msg_id, fields, info[0]["times_delivered"] if info else 1)
        for s, messages in R.xreadgroup(GROUP, ME, streams, count=5, block=500) or []:   # 2. new messages
            for msg_id, fields in messages:
                process(s, msg_id, fields, 1)


if __name__ == "__main__":
    main()

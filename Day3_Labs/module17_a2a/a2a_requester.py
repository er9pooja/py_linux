"""Module 17: agent A ("planner") sends A2A tasks to agent B ("calculator") and
receives their status updates. Starts the worker as a second process.

Run:  python a2a_requester.py
"""
import asyncio
import subprocess
import sys
import time
import uuid

from a2a_schema import AGENT_KEYS, ALLOWED, HOST, PORT, TERMINAL, Envelope, TaskRequest, TaskState

ME, PEER = "planner", "calculator"
updates: dict[str, list[Envelope]] = {}           # task_id -> status messages received
done: dict[str, asyncio.Event] = {}
T0 = time.perf_counter()


def propose(skill, **inputs) -> Envelope:
    return Envelope(task_id=uuid.uuid4().hex, sender=ME, recipient=PEER, kind="task.propose",
                    state=TaskState.PROPOSED, payload=TaskRequest(skill=skill, input=inputs).model_dump())


async def receive_loop(reader):
    while line := await reader.readline():
        env = Envelope.model_validate_json(line)
        if not env.verify(AGENT_KEYS[env.sender]):              # we check THEIR identity too
            print(f"  !! ignored status with a bad signature (task {env.task_id[:8]})")
            continue
        current = updates[env.task_id][-1].state if updates.get(env.task_id) else TaskState.PROPOSED
        if env.state not in ALLOWED.get(current, set()):          # enforce the task lifecycle
            print(f"  {time.perf_counter() - T0:5.2f}s  task {env.task_id[:8]}  ignored: illegal move "
                  f"{current.value} -> {env.state.value} ({env.payload.get('error')})")
            continue
        updates.setdefault(env.task_id, []).append(env)
        extra = env.payload.get("result") if env.state == TaskState.COMPLETED else env.payload.get("error")
        print(f"  {time.perf_counter() - T0:5.2f}s  task {env.task_id[:8]}  {env.state.value:<11}"
              + (f" {extra}" if extra is not None else ""))
        if env.state in TERMINAL:
            done.setdefault(env.task_id, asyncio.Event()).set()


async def send(writer, env: Envelope, sign=True):
    if sign:
        env.sign(AGENT_KEYS[ME])
    done.setdefault(env.task_id, asyncio.Event())
    writer.write((env.model_dump_json() + "\n").encode())
    await writer.drain()
    return env.task_id


async def ask(writer, env, timeout=60):
    """Synchronous request/response: send, then wait for the final state."""
    task_id = await send(writer, env)
    await asyncio.wait_for(done[task_id].wait(), timeout)
    return updates[task_id][-1]


async def main():
    worker = subprocess.Popen([sys.executable, "a2a_worker.py"])      # the second agent process
    try:
        for _ in range(50):                                            # wait until it listens
            try:
                reader, writer = await asyncio.open_connection(HOST, PORT)
                break
            except OSError:
                await asyncio.sleep(0.2)
        listener = asyncio.create_task(receive_loop(reader))

        print("\n1) Synchronous request/response: ask and wait")
        final = await ask(writer, propose("multiply", a=260, b=3))
        print(f"  -> final state {final.state.value}, result {final.payload['result']}")

        print("\n2) Async task handoff: send three tasks, keep working, collect results later")
        ids = [await send(writer, propose("multiply", a=180, b=2)),
               await send(writer, propose("divide", a=1, b=0)),
               await send(writer, propose("translate", text="hello"))]
        print("  (planner is free to do other work while the calculator works ...)")
        await asyncio.wait_for(asyncio.gather(*(done[i].wait() for i in ids)), 30)

        print("\n3) Identity checks")
        tampered = propose("multiply", a=2, b=2).sign(AGENT_KEYS[ME])
        tampered.payload["input"]["b"] = 1000                          # changed after signing
        await send(writer, tampered, sign=False)
        impostor = propose("multiply", a=1, b=1).sign(b"not-the-planner-key")
        await send(writer, impostor, sign=False)
        original = propose("multiply", a=3, b=3)
        await ask(writer, original)
        await send(writer, original, sign=False)                       # exact replay of a sent message
        await asyncio.sleep(1)

        print("\nLifecycle of each task:")
        for task_id, msgs in updates.items():
            print(f"  {task_id[:8]}: proposed -> " + " -> ".join(m.state.value for m in msgs))
        listener.cancel()
        writer.close()
    finally:
        worker.terminate()


if __name__ == "__main__":
    asyncio.run(main())

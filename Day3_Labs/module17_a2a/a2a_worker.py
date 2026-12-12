"""Module 17: agent B ("calculator"), a separate process that receives A2A tasks.

Run on its own:  python a2a_worker.py        (a2a_requester.py also starts it for you)
"""
import asyncio

from pydantic import ValidationError

from a2a_schema import AGENT_KEYS, HOST, PORT, Envelope, TaskRequest, TaskState, TaskUpdate

ME = "calculator"
seen_message_ids = set()                 # replay protection


async def ask_llm(question: str):        # optional skill that uses the Azure model
    from common import get_llm
    return (await get_llm().ainvoke(question)).content


async def multiply(a: float, b: float):
    await asyncio.sleep(1.0)             # pretend this takes a while
    return a * b


async def divide(a: float, b: float):
    await asyncio.sleep(0.5)
    return a / b                          # b = 0 -> the task fails


SKILLS = {"multiply": multiply, "divide": divide, "ask_llm": ask_llm}


async def handle_task(env: Envelope, send):
    """Drive one task through its lifecycle, sending a signed status message at each step."""
    async def status(state, result=None, error=None):
        reply = Envelope(task_id=env.task_id, sender=ME, recipient=env.sender, kind="task.status",
                         state=state, payload=TaskUpdate(result=result, error=error).model_dump())
        await send(reply.sign(AGENT_KEYS[ME]))

    # identity and safety checks: reject anything we cannot trust
    if env.recipient != ME:
        return await status(TaskState.REJECTED, error=f"not addressed to {ME}")
    if env.sender not in AGENT_KEYS or not env.verify(AGENT_KEYS[env.sender]):
        return await status(TaskState.REJECTED, error="bad signature: sender not authenticated")
    if env.message_id in seen_message_ids:
        return await status(TaskState.REJECTED, error="replayed message")
    seen_message_ids.add(env.message_id)
    try:
        request = TaskRequest(**env.payload)
    except ValidationError as e:
        return await status(TaskState.REJECTED, error=f"bad payload: {e.errors()[0]['msg']}")
    if request.skill not in SKILLS:
        return await status(TaskState.REJECTED, error=f"unknown skill {request.skill!r}; I offer {list(SKILLS)}")

    await status(TaskState.ACCEPTED)
    await status(TaskState.IN_PROGRESS)
    try:
        result = await SKILLS[request.skill](**request.input)
        await status(TaskState.COMPLETED, result=result)
    except Exception as e:
        await status(TaskState.FAILED, error=f"{type(e).__name__}: {e}")


async def on_connection(reader, writer):
    lock = asyncio.Lock()

    async def send(env: Envelope):
        async with lock:                  # one message per line, never interleaved mid-line
            writer.write((env.model_dump_json() + "\n").encode())
            await writer.drain()

    while line := await reader.readline():
        try:
            env = Envelope.model_validate_json(line)          # schema check
        except ValidationError as e:
            print(f"[{ME}] dropped invalid message: {e.errors()[0]['msg']}")
            continue
        print(f"[{ME}] received {env.kind} task={env.task_id[:8]} from {env.sender}")
        asyncio.create_task(handle_task(env, send))           # async: many tasks at once
    writer.close()


async def main():
    server = await asyncio.start_server(on_connection, HOST, PORT)
    print(f"[{ME}] listening on {HOST}:{PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())

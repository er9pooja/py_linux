"""Module 10 lab: a minimal Python harness that runs one tool-using agent to
completion, with a hard step limit and a kill switch.

The framework (LangChain) gives us the model and the tools.
The harness owns the loop:  model -> tool -> observation -> model -> ... -> answer
and adds what frameworks leave to you:
  - tool registry + result validation
  - hard step limit, retry budget, timeouts
  - kill switch (a STOP file, or Ctrl+C)
  - audit record before and after every step (audit.jsonl)

Files needed in the same folder: common.py, rag_tool.py, .env
Run:
  python module10_harness.py                     # runs to completion
  python module10_harness.py --max-steps 2       # hits the hard step limit
  python module10_harness.py --demo-kill 1       # operator pulls the kill switch after step 1
"""

import argparse
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as StepTimeout
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from common import get_llm
from rag_tool import ask_documents, get_chain, get_vector_db

# ---------------- harness limits ----------------
MAX_STEPS = 6              # hard step limit (one step = one model call + its tool calls)
MODEL_TIMEOUT = 60         # seconds per model call
TOOL_TIMEOUT = 60          # seconds per tool call (ask_documents also calls the model)
RETRY_BUDGET = 2           # total retries allowed for the whole run
MAX_RESULT_CHARS = 2000    # tool results longer than this are cut
KILL_SWITCH = Path("STOP")         # create this file to stop the agent
AUDIT_LOG = Path("audit.jsonl")    # one JSON line per event


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers, e.g. a nightly hotel rate times the number of nights."""
    return a * b


# ---------------- tool registry ----------------
TOOLS = {t.name: t for t in [ask_documents, multiply]}


class Harness:
    def __init__(self, max_steps=MAX_STEPS, demo_kill_after=None):
        self.max_steps = max_steps
        self.demo_kill_after = demo_kill_after
        self.run_id = uuid.uuid4().hex[:8]
        self.retries_left = RETRY_BUDGET
        self.step = 0
        self.model = get_llm().bind_tools(list(TOOLS.values()))
        # Several workers: a timed-out call keeps running in its thread (Python cannot
        # kill threads), so it must not block the calls that come after it.
        self.pool = ThreadPoolExecutor(max_workers=4)

        # Warm-up outside the timeouts: load the embedding model and FAISS index once,
        # so the first tool call is not slowed down by one-off start-up work.
        print("Warming up: loading embedding model and index ...")
        get_vector_db()
        get_chain()

    # ---- audit: what happened, when, in which run and step ----
    def audit(self, event, **data):
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "run_id": self.run_id, "step": self.step, "event": event, **data}
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def killed(self):
        return KILL_SWITCH.exists()

    # ---- timeout + retry budget around any call ----
    def call(self, fn, timeout, what):
        while True:
            try:
                return self.pool.submit(fn).result(timeout=timeout)
            except Exception as error:
                reason = "timeout" if isinstance(error, StepTimeout) else repr(error)
                self.audit("call_failed", what=what, reason=reason, retries_left=self.retries_left)
                if self.retries_left == 0:
                    raise RuntimeError(f"{what} failed and the retry budget is used up: {reason}")
                self.retries_left -= 1
                time.sleep(1)

    # ---- run one tool call safely and validate the result ----
    def run_tool(self, call):
        name, args = call["name"], call["args"]
        if name not in TOOLS:                                     # registry check
            return f"Error: unknown tool '{name}'. Available: {list(TOOLS)}"
        self.audit("tool_start", tool=name, args=args)
        start = time.perf_counter()
        try:
            result = self.call(lambda: TOOLS[name].invoke(args), TOOL_TIMEOUT, f"tool {name}")
            text = str(result)
            if not text.strip():                                  # result validation
                text = "Error: the tool returned an empty result."
            ok = not text.startswith("Error")
        except Exception as error:                                # bad args, crash, budget
            text, ok = f"Error: {error}", False
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
        self.audit("tool_end", tool=name, ok=ok, seconds=round(time.perf_counter() - start, 2),
                   result=text[:200])
        print(f"   tool {name}({args}) -> {text[:120]!r}")
        return text

    # ---- the model -> tool -> observation loop ----
    def run(self, question):
        messages = [
            SystemMessage("You are a company assistant. Use ask_documents for policy questions and "
                          "multiply for arithmetic. Never invent policy details. "
                          "Answer in plain text and include the Sources line from ask_documents."),
            HumanMessage(question),
        ]
        self.audit("run_start", question=question, max_steps=self.max_steps)
        print(f"Run {self.run_id}: {question}")

        if self.killed():
            return self.finish("killed", "Kill switch is on (STOP file exists). Delete it to run.")

        try:
            while True:
                if self.step >= self.max_steps:                   # hard step limit
                    return self.finish("step_limit", f"Stopped: reached the limit of {self.max_steps} steps.")
                if self.killed():                                 # kill switch, checked every step
                    return self.finish("killed", "Stopped by the kill switch.")

                self.step += 1
                self.audit("step_start", messages=len(messages))
                reply = self.call(lambda: self.model.invoke(messages), MODEL_TIMEOUT, "model")
                messages.append(reply)
                requested = [c["name"] for c in reply.tool_calls]
                self.audit("model_reply", tool_calls=requested, text=str(reply.content)[:200])
                print(f"\n[step {self.step}] model asked for: {requested or 'nothing - final answer'}")

                if not reply.tool_calls:                          # no tools requested = done
                    return self.finish("completed", reply.content)

                for call in reply.tool_calls:
                    if self.killed():
                        return self.finish("killed", "Stopped by the kill switch before a tool call.")
                    result = self.run_tool(call)
                    messages.append(ToolMessage(content=result, tool_call_id=call["id"]))

                self.audit("step_end")
                if self.demo_kill_after == self.step:             # simulate an operator
                    KILL_SWITCH.touch()
                    print("   (demo) operator created the STOP file")

        except KeyboardInterrupt:                                 # Ctrl+C is also a kill switch
            return self.finish("killed", "Stopped with Ctrl+C.")
        except Exception as error:
            return self.finish("error", f"Stopped after an error: {error}")

    def finish(self, status, answer):
        self.audit("run_end", status=status, steps=self.step, retries_left=self.retries_left)
        self.pool.shutdown(wait=False, cancel_futures=True)
        return {"run_id": self.run_id, "status": status, "steps": self.step, "answer": answer}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", default="I'm staying 3 nights in Tokyo. What is the most I can claim for the hotel?")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--demo-kill", type=int, help="create the STOP file after this step")
    args = parser.parse_args()

    result = Harness(args.max_steps, args.demo_kill).run(args.question)

    print("\n========== RESULT ==========")
    print(f"status: {result['status']}   steps: {result['steps']}   run_id: {result['run_id']}")
    print(result["answer"])
    print(f"\nAudit trail: {AUDIT_LOG} (filter by run_id {result['run_id']})")
    if KILL_SWITCH.exists():
        print(f"Note: {KILL_SWITCH} file exists - delete it before the next run.")

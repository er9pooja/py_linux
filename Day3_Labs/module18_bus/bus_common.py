"""Module 18: shared pieces for the Redis message bus.

Redis Streams give us a NATS/queue-style bus:
  a2a:tasks:<capability>   one stream per capability; agents that declare it read from it
  a2a:results:<agent>      replies for one requester
  a2a:dead                 dead-letter stream for messages that keep crashing their agent
  a2a:registry             who is on the bus and what they can do (discovery)
"""
import json
import os

import redis

from a2a_schema import Envelope, TaskRequest, TaskState, TaskUpdate  # noqa: F401  (Module 17 schema)

R = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=6379, decode_responses=True)

KEYS = {                                   # agent identities (Module 17): sign every message
    "planner": b"planner-demo-secret",
    "math-agent": b"math-demo-secret",
    "text-agent": b"text-demo-secret",
    "policy-agent": b"policy-demo-secret",
}
GROUP = "workers"                          # consumer group name used on every task stream
MAX_DELIVERIES = 3                         # after this many attempts -> dead-letter
REDELIVER_AFTER_MS = 2000                  # an un-acknowledged message is retried after 2 s


def task_stream(capability):
    return f"a2a:tasks:{capability}"


def result_stream(agent):
    return f"a2a:results:{agent}"


# ---------- discovery ----------
def register(name, capabilities):
    R.hset("a2a:registry", name, json.dumps({"capabilities": capabilities}))
    heartbeat(name)


def heartbeat(name):
    R.set(f"a2a:alive:{name}", 1, ex=5)     # disappears 5 s after the agent stops


def discover(capability=None):
    """Live agents (heartbeat present), optionally only those that declare `capability`."""
    found = {}
    for name, info in R.hgetall("a2a:registry").items():
        caps = json.loads(info)["capabilities"]
        if R.exists(f"a2a:alive:{name}") and (capability is None or capability in caps):
            found[name] = caps
    return found


def publish(stream, env: Envelope, key: bytes):
    R.xadd(stream, {"msg": env.sign(key).model_dump_json()}, maxlen=10_000)

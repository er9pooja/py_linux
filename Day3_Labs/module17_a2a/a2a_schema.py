"""Module 17: the A2A message schema (Pydantic) shared by both agents.

Envelope = who sent it, to whom, which task, what state, the payload, and a signature.
Task lifecycle:  proposed -> accepted -> in_progress -> completed | failed
                 proposed -> rejected
"""
import hashlib
import hmac
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskState(str, Enum):
    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


TERMINAL = {TaskState.COMPLETED, TaskState.FAILED, TaskState.REJECTED}

# The only legal moves. Nothing leaves a terminal state.
ALLOWED = {
    TaskState.PROPOSED: {TaskState.ACCEPTED, TaskState.REJECTED},
    TaskState.ACCEPTED: {TaskState.IN_PROGRESS, TaskState.FAILED},
    TaskState.IN_PROGRESS: {TaskState.COMPLETED, TaskState.FAILED},
}


class TaskRequest(BaseModel):          # payload of a task proposal
    skill: str                          # what the sender wants done, e.g. "multiply"
    input: dict[str, Any] = {}


class TaskUpdate(BaseModel):           # payload of a status message
    result: Any = None
    error: str | None = None


class Envelope(BaseModel):
    message_id: str = Field(default_factory=lambda: uuid.uuid4().hex)   # unique per message
    task_id: str                                                        # shared by all messages of a task
    sender: str
    recipient: str
    kind: Literal["task.propose", "task.status"]
    state: TaskState
    payload: dict[str, Any]
    sent_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    signature: str = ""

    # ---- identity: each agent signs with its own secret key (HMAC-SHA256) ----
    def _signed_bytes(self) -> bytes:
        return self.model_dump_json(exclude={"signature"}).encode()

    def sign(self, key: bytes) -> "Envelope":
        self.signature = hmac.new(key, self._signed_bytes(), hashlib.sha256).hexdigest()
        return self

    def verify(self, key: bytes) -> bool:
        expected = hmac.new(key, self._signed_bytes(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, self.signature)


# Agent identities and their keys. In production: a secrets manager, or public-key
# signatures / mTLS so that agents never share secrets.
AGENT_KEYS = {
    "planner": b"planner-demo-secret-change-me",
    "calculator": b"calculator-demo-secret-change-me",
}
HOST, PORT = "127.0.0.1", 8642

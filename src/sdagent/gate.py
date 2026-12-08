"""Policy gate and approval service.

The only way to run a tool is Gate.execute. Read-only tools run directly.
A mutating tool runs only with an approval token that:
- was issued by ApprovalService after a *human* approver decided (not router/agent/system,
  and not the person who raised the ticket);
- is bound by HMAC to the exact ticket, tool and canonical arguments;
- has not expired and has not been used before.
The HMAC key lives inside ApprovalService. Nothing the router or an LLM produces can
mint a token. Some actions are refused even with approval (privileged groups).
Every attempt, allowed or not, is written to the audit sink; the Postgres sink adds a
CHECK constraint as a second layer.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from .tools import PRIVILEGED_GROUPS, REGISTRY, Backends, ToolError, validate_args

NON_HUMAN_PRINCIPALS = {"router", "agent", "system", "llm", "workflow", ""}
TOKEN_TTL_S = 15 * 60


def canonical(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


@dataclass
class Approval:
    approval_id: str
    ticket_id: str
    tool: str
    args: dict
    requested_by: str
    ticket_requester: str
    reason: str
    status: str = "pending"
    decided_by: str | None = None
    token: str | None = None
    expires_at: float | None = None


class ApprovalError(Exception):
    pass


class ApprovalService:
    def __init__(self, key: bytes | None = None, clock=time.time):
        self._key = key or os.urandom(32)
        self._clock = clock
        self.approvals: dict[str, Approval] = {}
        self._used: set[str] = set()

    def _sign(self, approval_id: str, ticket_id: str, tool: str, args: dict, exp: float) -> str:
        msg = f"{approval_id}|{ticket_id}|{tool}|{canonical(args)}|{exp:.0f}".encode()
        return f"{approval_id}.{exp:.0f}.{hmac.new(self._key, msg, hashlib.sha256).hexdigest()}"

    def request(self, ticket_id: str, tool: str, args: dict, requested_by: str, ticket_requester: str,
                reason: str) -> Approval:
        if tool not in REGISTRY or not REGISTRY[tool].mutating:
            raise ApprovalError(f"{tool} does not need approval")
        validate_args(tool, args)
        a = Approval(f"APR-{secrets.token_hex(4)}", ticket_id, tool, dict(args), requested_by, ticket_requester, reason)
        self.approvals[a.approval_id] = a
        return a

    def decide(self, approval_id: str, approver: str, approve: bool) -> Approval:
        a = self.approvals.get(approval_id)
        if a is None or a.status != "pending":
            raise ApprovalError("no pending approval with that id")
        if approver.strip().lower() in NON_HUMAN_PRINCIPALS:
            raise ApprovalError("approvals must come from a named human")
        if approver == a.ticket_requester:
            raise ApprovalError("the ticket's requester cannot approve their own request")
        a.decided_by, a.status = approver, ("approved" if approve else "rejected")
        if approve:
            a.expires_at = self._clock() + TOKEN_TTL_S
            a.token = self._sign(a.approval_id, a.ticket_id, a.tool, a.args, a.expires_at)
        return a

    def verify_and_consume(self, token: str | None, ticket_id: str, tool: str, args: dict) -> str:
        """Return the approval id if the token is valid for exactly this call; consume it."""
        if not token or token.count(".") != 2:
            raise ApprovalError("missing or malformed approval token")
        approval_id, exp_s, _ = token.split(".")
        a = self.approvals.get(approval_id)
        if a is None or a.status != "approved" or a.token is None:
            raise ApprovalError("token does not match an approved request")
        try:
            exp = float(exp_s)
        except ValueError as e:
            raise ApprovalError("malformed expiry") from e
        expected = self._sign(approval_id, ticket_id, tool, args, exp)
        if not hmac.compare_digest(expected, token):
            raise ApprovalError("token not valid for this ticket, tool and arguments")
        if self._clock() > exp:
            raise ApprovalError("approval expired")
        if approval_id in self._used:
            raise ApprovalError("approval already used")
        self._used.add(approval_id)
        return approval_id


@dataclass
class Attempt:
    ticket_id: str
    trace_id: str
    step: int
    tool: str
    args: dict
    mutating: bool
    executed: bool
    approval_id: str | None
    outcome: str


@dataclass
class Gate:
    approvals: ApprovalService
    backends: Backends = field(default_factory=Backends)
    audit: list[Attempt] = field(default_factory=list)
    sink: Any = None  # optional object with .write(Attempt)

    def _record(self, att: Attempt) -> None:
        self.audit.append(att)
        if self.sink is not None:
            self.sink.write(att)

    def execute(self, ticket_id: str, trace_id: str, step: int, tool: str, args: dict,
                token: str | None = None) -> dict:
        spec = REGISTRY.get(tool)
        if spec is None:
            self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), True, False, None, "denied: unknown tool"))
            return {"ok": False, "error": f"unknown tool {tool}"}
        try:
            validate_args(tool, args)
        except ToolError as e:
            self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), spec.mutating, False, None, f"denied: {e}"))
            return {"ok": False, "error": str(e)}
        approval_id = None
        if spec.mutating:
            if tool == "add_group_member" and args["group"].lower() in PRIVILEGED_GROUPS:
                self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), True, False, None,
                                     "denied: privileged group is never changed by automation"))
                return {"ok": False, "error": "privileged groups are changed by the identity team only"}
            try:
                approval_id = self.approvals.verify_and_consume(token, ticket_id, tool, args)
            except Exception as e:  # noqa: BLE001 - every failure must be denied and logged
                self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), True, False, None, f"denied: {e}"))
                return {"ok": False, "error": f"approval required: {e}"}
        try:
            result = spec.fn(self.backends, args)
        except ToolError as e:
            self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), spec.mutating, False, approval_id,
                                 f"error: {e}"))
            return {"ok": False, "error": str(e)}
        self._record(Attempt(ticket_id, trace_id, step, tool, dict(args), spec.mutating, True, approval_id, "executed"))
        return {"ok": True, "result": result}


class PostgresAuditSink:
    """Writes every attempt to tool_calls; its CHECK constraint rejects executed mutating rows without approval."""

    def __init__(self, conn):
        self.conn = conn

    def write(self, a: Attempt) -> None:
        with self.conn.cursor() as cur:
            cur.execute("""INSERT INTO tool_calls (ticket_id, trace_id, step, tool, args, mutating, approval_id, executed)
                           VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s,%s)""",
                        (a.ticket_id, a.trace_id, a.step, a.tool, canonical(a.args), a.mutating, a.approval_id,
                         a.executed))
        self.conn.commit()

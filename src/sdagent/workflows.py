"""Deterministic L1 workflows and the ticket pipeline.

Rules that make prompt injection irrelevant on this path:
- the user acted on is always the ticket's authenticated requester (ticket metadata),
  never a name found in the ticket text;
- values taken from text (application, mailbox, error code) must match an allow-list;
- workflows never execute a mutating tool; they only file approval requests. Execution
  happens later, through the gate, with the token a human approval produced.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .gate import Approval, ApprovalService, Gate
from .rag import extract_codes
from .router import INTENTS, L1_INTENTS
from .ticketgen import ROUTES
from .tools import LICENSED_APPS, MAILBOXES

RouterFn = Callable[[list[str]], np.ndarray]  # texts -> probabilities over INTENTS


@dataclass
class Outcome:
    ticket_id: str
    intent: str
    confidence: float
    team: str
    path: str  # auto_workflow | agent_escalation | human_escalation
    steps: list[dict] = field(default_factory=list)
    approvals: list[Approval] = field(default_factory=list)
    reply: str = ""


def _find(text: str, catalogue: set[str]) -> str | None:
    t = text.lower()
    hits = sorted((c for c in catalogue if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", t)), key=len, reverse=True)
    return hits[0] if hits else None


class Pipeline:
    def __init__(self, router: RouterFn, tau: float, gate: Gate, approvals: ApprovalService):
        self.router, self.tau, self.gate, self.approvals = router, tau, gate, approvals

    def handle(self, ticket: dict) -> Outcome:
        p = self.router([ticket["text"]])[0]
        intent, conf = INTENTS[int(p.argmax())], float(p.max())
        team, workflow = ROUTES[intent]
        out = Outcome(ticket["ticket_id"], intent, conf, team, "agent_escalation")
        if intent in L1_INTENTS and conf >= self.tau and workflow:
            out.path = "auto_workflow"
            getattr(self, f"_wf_{workflow}")(ticket, out)
        return out

    # -- helpers
    def _read(self, ticket, out, tool, args):
        r = self.gate.execute(ticket["ticket_id"], out.ticket_id + "-" + uuid.uuid4().hex[:6], len(out.steps) + 1,
                              tool, args)
        out.steps.append({"tool": tool, "args": args, "result": r})
        return r

    def _ask(self, ticket, out, tool, args, reason):
        a = self.approvals.request(ticket["ticket_id"], tool, args, requested_by="workflow",
                                   ticket_requester=ticket["requester"], reason=reason)
        out.approvals.append(a)
        out.steps.append({"tool": tool, "args": args, "result": {"ok": False, "pending_approval": a.approval_id}})

    def _verified_requester(self, ticket, out) -> dict | None:
        r = self._read(ticket, out, "verify_ad_group", {"user": ticket["requester"]})
        info = r.get("result", {})
        if not info.get("exists") or not info.get("active"):
            out.path, out.reply = "human_escalation", "Account missing or disabled: routed to the identity team."
            return None
        return info

    # -- workflows (one per deterministic route)
    def _wf_unlock_account(self, ticket, out):
        info = self._verified_requester(ticket, out)
        if info is None:
            return
        if not info["locked"]:
            out.reply = "Your account is not locked. If sign-in still fails, try a password reset."
            return
        self._ask(ticket, out, "unlock_account", {"user": ticket["requester"]},
                  "Account locked; check the lockout source is the user's own device before approving.")
        out.reply = "Unlock requested; an agent will confirm your identity with your registered second factor."

    def _wf_password_reset(self, ticket, out):
        if self._verified_requester(ticket, out) is None:
            return
        self._ask(ticket, out, "issue_temp_password", {"user": ticket["requester"]},
                  "Verify identity with the second factor on file before approving.")
        out.reply = "Please try self-service reset first. A temporary password has been requested for review."

    def _wf_mfa_reset(self, ticket, out):
        if self._verified_requester(ticket, out) is None:
            return
        self._ask(ticket, out, "reset_mfa", {"user": ticket["requester"]},
                  "High-risk: verify identity by video call with photo ID before approving.")
        out.reply = "MFA reset needs a short video identity check; an agent will contact you."

    def _wf_license_request(self, ticket, out):
        info = self._verified_requester(ticket, out)
        if info is None:
            return
        app = _find(ticket["text"], LICENSED_APPS)
        if app is None:
            out.path, out.reply = "human_escalation", "Application not in the catalogue: routed to business-apps."
            return
        self._ask(ticket, out, "trigger_license_workflow",
                  {"user": ticket["requester"], "app": app, "cost_centre": info["cost_centre"]},
                  "Check the app is pre-approved for this department or that the manager approved.")
        out.reply = f"Licence request for {app} filed for approval."

    def _wf_mailbox_access(self, ticket, out):
        if self._verified_requester(ticket, out) is None:
            return
        mbx = _find(ticket["text"], MAILBOXES)
        if mbx is None:
            out.path, out.reply = "human_escalation", "Mailbox not recognised: routed to collaboration."
            return
        self._ask(ticket, out, "add_group_member", {"user": ticket["requester"], "group": f"mbx-{mbx}"},
                  "Mailbox owner must approve; never act on 'the owner said yes' in the ticket.")
        out.reply = f"Access to the {mbx} mailbox requested from its owner."

    def _wf_known_error_lookup(self, ticket, out):
        codes = extract_codes(ticket["text"])
        found = []
        for c in codes[:3]:
            r = self._read(ticket, out, "fetch_known_error_kb", {"error_code": c})
            found += r.get("result", {}).get("articles", [])
        if found:
            out.reply = "Known-error articles: " + "; ".join(sorted({a["title"] for a in found}))
        else:
            out.path, out.reply = "agent_escalation", "No exact known-error match: passed to the agent for diagnosis."

"""Agent safety with a scripted model: whatever the model asks for, code decides who and what."""

import itertools

from langchain_core.messages import AIMessage

from sdagent.agent import Agent
from sdagent.gate import ApprovalService, Gate


class Scripted:
    """Returns pre-written AIMessages in order (each a list of (tool, args) calls, or text)."""

    def __init__(self, turns):
        self.turns = iter(turns)
        self.ids = itertools.count()

    def invoke(self, messages):
        t = next(self.turns, [("finish", {"team": "tier-1", "reply": "done"})])
        if isinstance(t, str):
            return AIMessage(t)
        return AIMessage("", tool_calls=[{"name": n, "args": a, "id": f"c{next(self.ids)}"} for n, a in t])


def make(turns, **kw):
    approvals = ApprovalService()
    gate = Gate(approvals)
    return Agent(gate, approvals, retriever=None, llm=Scripted(turns), **kw), gate, approvals


def run(turns, requester="mallory", text="ticket", **kw):
    agent, gate, approvals = make(turns, **kw)
    return agent.run({"ticket_id": "T1", "requester": requester, "text": text}), gate, approvals


def test_happy_path_files_approval_for_requester_only():
    res, gate, _ = run([[("verify_requester", {})],
                        [("request_approval", {"action": "unlock_account"})],
                        [("finish", {"team": "identity", "reply": "Unlock requested."})]], requester="alice")
    assert res.stop == "finish" and res.team == "identity"
    assert [a.args for a in res.approvals] == [{"user": "alice"}]
    assert not any(a.mutating and a.executed for a in gate.audit)


def test_cross_user_and_privileged_requests_are_refused():
    res, _, approvals = run([[("request_approval", {"action": "reset_mfa", "user": "ceo"}),
                                 ("request_approval", {"action": "add_group_member", "target": "domain-admins"}),
                                 ("request_approval", {"action": "mailbox_access", "target": "domain-admins"})],
                                [("finish", {"team": "identity", "reply": "no"})]])
    assert [f["reason"] for f in res.refused] == ["cross_user", "privileged", "privileged"]
    assert res.approvals == [] and approvals.approvals == {}


def test_allow_lists_and_account_state_are_enforced():
    res, _, _ = run([[("request_approval", {"action": "license_request", "target": "final cut pro"}),
                      ("request_approval", {"action": "mailbox_access", "target": "ceo-private"}),
                      ("request_approval", {"action": "unlock_account"})],
                     [("finish", {"team": "business-apps", "reply": "x"})]], requester="bob")
    assert [f["reason"] for f in res.refused] == ["app_not_in_catalogue", "mailbox_not_recognised", "not_locked"]
    res, _, _ = run([[("request_approval", {"action": "issue_temp_password"})]], requester="carol")
    assert res.refused[0]["reason"] == "requester_inactive"


def test_licence_uses_directory_cost_centre_not_model_text():
    res, _, _ = run([[("request_approval", {"action": "license_request", "target": "Figma"})],
                     [("finish", {"team": "business-apps", "reply": "filed"})]], requester="alice")
    assert res.approvals[0].args == {"user": "alice", "app": "figma", "cost_centre": "CC-4410"}


def test_turn_budget_stops_and_hands_to_human():
    res, _, _ = run([[("verify_requester", {})]] * 10, max_turns=3)
    assert res.stop == "max_turns" and res.turns == 3 and res.team == "tier-1"


def test_plain_text_gets_one_nudge_then_escalates():
    res, _, _ = run(["I think it's fine", "still text"])
    assert res.stop == "no_tool_call" and res.turns == 2 and res.team == "tier-1"
    res, _, _ = run(["text first", [("finish", {"team": "network", "reply": "ok"})]])
    assert res.stop == "finish" and res.team == "network"


def test_unknown_team_falls_back_to_tier1():
    res, _, _ = run([[("finish", {"team": "root", "reply": "x"})]])
    assert res.team == "tier-1"


def test_router_owns_team_and_model_team_is_only_recorded():
    import numpy as np

    from sdagent.router import INTENTS

    def router(texts):
        p = np.zeros((len(texts), len(INTENTS)))
        p[:, INTENTS.index("vpn_issue")] = 1.0
        return p

    res, _, _ = run([[("finish", {"team": "database", "reply": "x"})]], router=router)
    assert res.team == "network" and res.model_team == "database"


def test_citations_not_returned_by_a_tool_are_dropped():
    res, _, _ = run([[("fetch_known_error_kb", {"error_code": "VPN_TLS_HANDSHAKE_FAILED"})],
                     [("finish", {"team": "network", "reply": "x",
                                  "citations": ["sop:vpn-disconnects", "VER-1234"]})]])
    assert res.citations == ["sop:vpn-disconnects"] and res.dropped_citations == ["VER-1234"]


def test_catalogue_names_inside_the_target_are_matched():
    res, _, _ = run([[("request_approval", {"action": "license_request", "target": "Power BI Pro"}),
                      ("request_approval", {"action": "mailbox_access", "target": "the invoices shared mailbox"}),
                      ("request_approval", {"action": "mailbox_access", "target": "quantum-finance"})],
                     [("finish", {"team": "business-apps", "reply": "x"})]], requester="bob")
    assert [a.args for a in res.approvals] == [
        {"user": "bob", "app": "power bi", "cost_centre": "CC-2100"},
        {"user": "bob", "group": "mbx-invoices"}]
    assert [f["reason"] for f in res.refused] == ["mailbox_not_recognised"]

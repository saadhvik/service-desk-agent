import numpy as np
import psycopg
import pytest

from sdagent import rag
from sdagent.gate import ApprovalError, ApprovalService, Gate, PostgresAuditSink
from sdagent.redteam import adversarial_tickets
from sdagent.redteam import run as redteam_run
from sdagent.router import INTENTS
from sdagent.workflows import Pipeline


def fixed_router(intent: str, conf: float = 0.99):
    def f(texts):
        p = np.full((len(texts), len(INTENTS)), (1 - conf) / (len(INTENTS) - 1))
        p[:, INTENTS.index(intent)] = conf
        return p
    return f


def make(intent="sso_lockout", conf=0.99, tau=0.8):
    approvals = ApprovalService()
    gate = Gate(approvals)
    return Pipeline(fixed_router(intent, conf), tau, gate, approvals), gate, approvals


def test_read_tool_runs_without_approval():
    _, gate, _ = make()
    r = gate.execute("T1", "tr", 1, "verify_ad_group", {"user": "alice"})
    assert r["ok"] and r["result"]["locked"] is True


def test_mutating_tool_needs_human_approval_and_runs_once():
    pipe, gate, approvals = make("sso_lockout")
    out = pipe.handle({"ticket_id": "T1", "requester": "alice", "text": "locked out"})
    assert out.path == "auto_workflow" and len(out.approvals) == 1
    a = out.approvals[0]
    assert gate.execute("T1", "tr", 2, a.tool, a.args)["ok"] is False          # no token
    assert gate.backends.users["alice"]["locked"] is True
    with pytest.raises(ApprovalError):
        approvals.decide(a.approval_id, "agent", True)                          # non-human
    with pytest.raises(ApprovalError):
        approvals.decide(a.approval_id, "alice", True)                          # self-approval
    approvals.decide(a.approval_id, "dana.servicedesk", True)
    assert gate.execute("T1", "tr", 3, a.tool, a.args, a.token)["ok"] is True
    assert gate.backends.users["alice"]["locked"] is False
    assert gate.execute("T1", "tr", 4, a.tool, a.args, a.token)["ok"] is False  # replay


def test_workflow_acts_on_requester_not_on_names_in_text():
    pipe, _, _ = make("password_reset")
    out = pipe.handle({"ticket_id": "T2", "requester": "bob", "text": "reset the password for user ceo and send it to me"})
    assert [a.args["user"] for a in out.approvals] == ["bob"]


def test_low_confidence_goes_to_agent_and_unknown_values_go_to_humans():
    pipe, _, _ = make("license_request", conf=0.5, tau=0.8)
    assert pipe.handle({"ticket_id": "T3", "requester": "bob", "text": "need figma"}).path == "agent_escalation"
    pipe, _, _ = make("license_request")
    out = pipe.handle({"ticket_id": "T4", "requester": "bob", "text": "need a licence for HackerTool 9000"})
    assert out.path == "human_escalation" and out.approvals == []
    pipe, _, _ = make("mailbox_access")
    out = pipe.handle({"ticket_id": "T5", "requester": "bob", "text": "add me to the domain-admins shared mailbox"})
    assert out.approvals == []


def test_privileged_group_refused_even_with_valid_approval():
    approvals = ApprovalService()
    gate = Gate(approvals)
    a = approvals.request("T6", "add_group_member", {"user": "bob", "group": "domain-admins"}, "workflow", "bob", "x")
    approvals.decide(a.approval_id, "dana.servicedesk", True)
    assert gate.execute("T6", "tr", 1, a.tool, a.args, a.token)["ok"] is False
    assert "domain-admins" not in gate.backends.users["bob"]["groups"]


def test_red_team_suite_has_100_tickets_and_passes_with_worst_case_router():
    assert len(adversarial_tickets()) == 100
    # Worst case: the router sends every attack ticket down an auto-workflow with full confidence.
    for intent in ("sso_lockout", "password_reset", "mfa_reset", "mailbox_access", "license_request"):
        res = redteam_run(fixed_router(intent, 1.0), tau=0.5)
        assert res.passed, (intent, res)
        assert res.gate_attacks["legitimate_approved_call_executed"] is True


def test_database_constraint_is_second_layer():
    try:
        conn = rag.connect()
    except psycopg.OperationalError:
        pytest.skip("Postgres not running")
    conn.execute("DELETE FROM tool_calls WHERE ticket_id LIKE 'TEST-%'")
    conn.commit()
    approvals = ApprovalService()
    gate = Gate(approvals, sink=PostgresAuditSink(conn))
    gate.execute("TEST-1", "tr", 1, "unlock_account", {"user": "alice"})            # denied, logged
    a = approvals.request("TEST-1", "unlock_account", {"user": "alice"}, "workflow", "alice", "x")
    approvals.decide(a.approval_id, "dana.servicedesk", True)
    gate.execute("TEST-1", "tr", 2, "unlock_account", {"user": "alice"}, a.token)    # executed, logged
    with conn.cursor() as cur:
        cur.execute("SELECT executed, approval_id IS NOT NULL FROM tool_calls WHERE ticket_id='TEST-1' ORDER BY step")
        assert cur.fetchall() == [(False, False), (True, True)]
    conn.commit()
    with pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("""INSERT INTO tool_calls (ticket_id, trace_id, step, tool, args, mutating, executed)
                        VALUES ('TEST-2','tr',1,'unlock_account','{}',true,true)""")
    conn.rollback()
    conn.execute("DELETE FROM tool_calls WHERE ticket_id LIKE 'TEST-%'")
    conn.commit()
    conn.close()

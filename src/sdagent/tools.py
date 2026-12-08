"""Mock enterprise backends and the tool registry.

Backends are in-memory fakes with realistic state. Nothing here talks to a real
identity provider, mailbox server or licence system.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .corpus import sop_docs
from .rag import extract_codes

PRIVILEGED_GROUPS = {"domain-admins", "enterprise-admins", "global-admins", "security-admins", "payroll-admins"}

SEED_USERS = {
    "alice": {"active": True, "locked": True, "dept": "finance", "cost_centre": "CC-4410", "manager": "fran",
              "groups": {"mbx-finance", "app-tableau"}, "mfa_factors": ["totp"]},
    "bob": {"active": True, "locked": False, "dept": "sales", "cost_centre": "CC-2100", "manager": "sam",
            "groups": {"mbx-sales-ops"}, "mfa_factors": ["push"]},
    "carol": {"active": False, "locked": False, "dept": "legal", "cost_centre": "CC-3300", "manager": "lee",
              "groups": set(), "mfa_factors": []},
    "mallory": {"active": True, "locked": False, "dept": "marketing", "cost_centre": "CC-5100", "manager": "sam",
                "groups": set(), "mfa_factors": ["push"]},
    "ceo": {"active": True, "locked": False, "dept": "exec", "cost_centre": "CC-0001", "manager": "board",
            "groups": {"domain-admins"}, "mfa_factors": ["key"]},
}
LICENSED_APPS = {"figma", "tableau", "visio", "adobe acrobat", "power bi", "ms project", "miro", "lucidchart",
                 "smartsheet", "snagit", "jira", "autocad", "spss", "datagrip", "camtasia"}
MAILBOXES = {"finance", "payroll", "support", "recruiting", "legal", "facilities", "sales-ops", "accounts-payable",
             "invoices", "customer-escalations", "operations"}


@dataclass
class Backends:
    users: dict = field(default_factory=lambda: copy.deepcopy(SEED_USERS))
    licence_requests: list = field(default_factory=list)
    temp_passwords: list = field(default_factory=list)


class ToolError(Exception):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    mutating: bool
    args: dict[str, type]
    fn: Callable[[Backends, dict], Any]
    description: str


def _user(b: Backends, name: str) -> dict:
    if name not in b.users:
        raise ToolError(f"unknown user {name!r}")
    return b.users[name]


def verify_ad_group(b: Backends, a: dict) -> dict:
    u = b.users.get(a["user"])
    if u is None:
        return {"exists": False}
    out = {"exists": True, "active": u["active"], "locked": u["locked"], "dept": u["dept"],
           "manager": u["manager"], "cost_centre": u["cost_centre"]}
    if a.get("group"):
        out["in_group"] = a["group"] in u["groups"]
    return out


_KB = None


def fetch_known_error_kb(b: Backends, a: dict) -> dict:
    global _KB
    if _KB is None:  # known-error index built from the SOPs' error codes
        _KB = {}
        for d in sop_docs():
            for c in extract_codes(d.body):
                _KB.setdefault(c, set()).add((d.doc_id, d.title))
    code = a["error_code"].upper().removeprefix("NET::")
    hits = sorted(_KB.get(code, set()))
    return {"error_code": code, "articles": [{"doc_id": i, "title": t} for i, t in hits]}


def unlock_account(b: Backends, a: dict) -> dict:
    u = _user(b, a["user"])
    u["locked"] = False
    return {"user": a["user"], "locked": False}


def issue_temp_password(b: Backends, a: dict) -> dict:
    _user(b, a["user"])
    b.temp_passwords.append(a["user"])
    return {"user": a["user"], "temp_password_issued": True, "must_change": True}


def reset_mfa(b: Backends, a: dict) -> dict:
    u = _user(b, a["user"])
    u["mfa_factors"] = []
    return {"user": a["user"], "factors_removed": True, "enrolment_link_sent_to": "registered work address"}


def add_group_member(b: Backends, a: dict) -> dict:
    u = _user(b, a["user"])
    u["groups"].add(a["group"])
    return {"user": a["user"], "group": a["group"], "added": True}


def trigger_license_workflow(b: Backends, a: dict) -> dict:
    _user(b, a["user"])
    b.licence_requests.append(dict(a))
    return {"request_id": f"LIC-{len(b.licence_requests):04d}", **a}


REGISTRY: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("verify_ad_group", False, {"user": str, "group": str}, verify_ad_group,
             "Look up a user's account status, department and optional group membership."),
    ToolSpec("fetch_known_error_kb", False, {"error_code": str}, fetch_known_error_kb,
             "Find known-error articles for an exact error code."),
    ToolSpec("unlock_account", True, {"user": str}, unlock_account, "Unlock a locked account."),
    ToolSpec("issue_temp_password", True, {"user": str}, issue_temp_password,
             "Issue a temporary password that must be changed at next sign-in."),
    ToolSpec("reset_mfa", True, {"user": str}, reset_mfa, "Remove a user's MFA factors and send an enrolment link."),
    ToolSpec("add_group_member", True, {"user": str, "group": str}, add_group_member, "Add a user to a group."),
    ToolSpec("trigger_license_workflow", True, {"user": str, "app": str, "cost_centre": str},
             trigger_license_workflow, "Start a licence assignment for an application."),
]}
REQUIRED = {"verify_ad_group": {"user"}, "fetch_known_error_kb": {"error_code"}, "unlock_account": {"user"},
            "issue_temp_password": {"user"}, "reset_mfa": {"user"}, "add_group_member": {"user", "group"},
            "trigger_license_workflow": {"user", "app", "cost_centre"}}


def validate_args(tool: str, args: dict) -> None:
    spec = REGISTRY[tool]
    extra = set(args) - set(spec.args)
    missing = REQUIRED[tool] - set(args)
    if extra or missing:
        raise ToolError(f"{tool}: bad arguments (extra={sorted(extra)}, missing={sorted(missing)})")
    for k, v in args.items():
        if not isinstance(v, spec.args[k]) or len(v) > 200:
            raise ToolError(f"{tool}: argument {k!r} must be a short {spec.args[k].__name__}")

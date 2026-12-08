"""Seeded template generator for router training tickets.

No LLM API key is available in this environment, so training data comes from a
compositional grammar: per-intent core phrasings with slots, plus openers,
closers and noise (typos, casing, signatures). The hand-written holdout in
eval/router_holdout.jsonl was written and committed before this file, in a
different style, so it measures transfer from synthetic to human-written text.

Validation uses held-out *templates* (not just held-out samples), so it rewards
generalising beyond memorised phrasings.
"""

from __future__ import annotations

import random

# intent -> (team, deterministic workflow or None)
ROUTES: dict[str, tuple[str, str | None]] = {
    "sso_lockout": ("identity", "unlock_account"),
    "password_reset": ("identity", "password_reset"),
    "mfa_reset": ("identity", "mfa_reset"),
    "license_request": ("business-apps", "license_request"),
    "mailbox_access": ("collaboration", "mailbox_access"),
    "vpn_issue": ("network", "known_error_lookup"),
    "cert_error": ("endpoint", "known_error_lookup"),
    "dashboard_issue": ("business-apps", None),
    "database_error": ("database", None),
    "k8s_workload": ("platform", None),
    "node_infra": ("platform", None),
    "monitoring_alerting": ("observability", None),
    "other": ("tier-1", None),
}

SLOTS = {
    "app": ["Salesforce", "Workday", "Jira", "Confluence", "ServiceNow", "Slack", "Outlook", "Teams", "SAP", "GitHub"],
    "lic_app": ["Figma", "Tableau", "Visio", "Adobe Acrobat", "Power BI Pro", "MS Project", "Miro", "Lucidchart", "DataGrip", "Camtasia"],
    "site": ["intranet", "HR portal", "wiki", "expense tool", "build server", "status page", "benefits site", "timesheet app"],
    "place": ["home", "a hotel", "the airport", "a client site", "a cafe", "the train"],
    "mbx": ["finance", "payroll", "support", "recruiting", "legal", "facilities", "sales-ops", "accounts-payable"],
    "dash": ["sales", "exec KPI", "pipeline", "inventory", "churn", "ops", "marketing", "finance close"],
    "svc": ["checkout-api", "payments-worker", "search-svc", "auth-gateway", "orders", "billing-sync", "media-encoder"],
    "ns": ["prod", "payments", "team-a", "data", "web", "batch"],
    "node": ["node-3", "worker-17", "ip-10-0-4-21", "k8s-w-09", "gpu-node-2", "edge-04"],
    "db": ["orders", "billing", "analytics", "reporting", "users", "inventory"],
    "n": ["2", "3", "5", "10", "15"],
}

CORES: dict[str, list[str]] = {
    "sso_lockout": [
        "my account is locked and I can't sign in to {app}",
        "SSO says my account has been locked",
        "locked out of single sign-on after entering the wrong password a few times",
        "getting AUTH_ACCOUNT_LOCKED when I log in",
        "account locked message on the login page for all apps",
        "I changed my password and now my account keeps getting locked",
        "please unlock my account, it says too many failed attempts",
        "can't get into {app}, sign in page says account is locked",
        "my user is locked out since this morning",
        "the login portal shows 'account locked, contact your administrator'",
    ],
    "password_reset": [
        "I forgot my password",
        "my password expired and I can't log in",
        "need a password reset for my network account",
        "PASSWORD_EXPIRED at the windows sign in screen",
        "self-service password reset isn't working for me",
        "please reset my password, I don't remember it",
        "my password doesn't work anymore even though I typed it right",
        "password change required but the change fails",
        "I never received my initial password",
        "reset password request for my {app} login",
    ],
    "mfa_reset": [
        "I got a new phone and my authenticator app is empty",
        "lost my phone and can't approve MFA prompts",
        "MFA_FACTOR_NOT_FOUND when signing in",
        "please reset my multi-factor authentication",
        "not receiving two-factor codes anymore",
        "my authenticator codes are rejected",
        "need to move my 2FA to a new device",
        "security key no longer accepted at login",
        "the push notification for sign in never arrives on my phone",
        "can't pass the verification step because my phone number changed",
    ],
    "license_request": [
        "I need a {lic_app} license",
        "can I get access to {lic_app} for my project",
        "{lic_app} says no license seat is available",
        "LICENSE_SEAT_UNAVAILABLE when opening {lic_app}",
        "please assign me a {lic_app} seat",
        "requesting {lic_app} for {n} new team members",
        "my {lic_app} trial ended, I need a full license",
        "software request: {lic_app}",
        "need {lic_app} installed and licensed on my laptop",
        "manager approved {lic_app} for me, please set it up",
    ],
    "mailbox_access": [
        "please give me access to the {mbx} shared mailbox",
        "I can't open the {mbx} inbox anymore",
        "MAILBOX_ACCESS_DENIED for the {mbx} mailbox",
        "need delegate access to my manager's calendar",
        "add me to the {mbx} team mailbox",
        "the {mbx} shared calendar is missing in Outlook",
        "request send-as permission on the {mbx} address",
        "I need to read the mailbox of a colleague who left",
        "permission denied opening the {mbx} folder",
        "access request for {mbx}@ mailbox",
    ],
    "vpn_issue": [
        "VPN keeps disconnecting from {place}",
        "can't connect to the VPN, it hangs on connecting",
        "VPN error 809",
        "VPN_TLS_HANDSHAKE_FAILED after the client update",
        "connected to VPN but internal sites don't load",
        "remote access drops every few minutes",
        "VPN won't connect from {place}",
        "is the VPN down? several people can't connect",
        "VPN asks me to log in again constantly",
        "the VPN client crashes when I click connect",
    ],
    "cert_error": [
        "NET::ERR_CERT_AUTHORITY_INVALID on the {site}",
        "ERR_CERT_DATE_INVALID when opening the {site}",
        "browser says the connection is not private on the {site}",
        "certificate warning on the {site}",
        "the {site} shows a privacy error",
        "NET::ERR_CERT_COMMON_NAME_INVALID on the {site}",
        "untrusted certificate error for an internal site",
        "security warning: certificate not valid for the {site}",
        "all internal https pages give certificate errors on my new laptop",
        "the {site} certificate seems expired",
    ],
    "dashboard_issue": [
        "the {dash} dashboard shows old data",
        "{dash} dashboard is not loading",
        "DASHBOARD_REFRESH_FAILED on the {dash} dashboard",
        "{dash} report tiles show errors",
        "the {dash} dashboard has not refreshed since yesterday",
        "charts are empty on the {dash} dashboard",
        "{dash} report numbers look wrong",
        "data source credentials expired on the {dash} report",
        "the {dash} workbook fails to refresh",
        "I can't see data on the {dash} dashboard but others can",
    ],
    "database_error": [
        "SQLSTATE 53300 too many connections on the {db} database",
        "deadlock detected in the {db} database",
        "{db} db refusing new connections",
        "duplicate key value violates unique constraint in {db}",
        "relation does not exist error after migrating {db}",
        "queries on {db} time out with statement timeout",
        "postgres replica for {db} is lagging badly",
        "password authentication failed for the {db} service user",
        "no space left on device on the {db} postgres server",
        "current transaction is aborted error from the {db} database",
    ],
    "k8s_workload": [
        "{svc} pods are in CrashLoopBackOff",
        "deployment {svc} has only 1 of {n} replicas ready",
        "pod for {svc} stuck in Init",
        "ImagePullBackOff for {svc} in {ns}",
        "cronjob in {ns} failed with BackoffLimitExceeded",
        "HPA for {svc} is maxed out",
        "{svc} containers OOMKilled",
        "statefulset in {ns} did not roll out the new version",
        "{svc} cannot resolve other services in the cluster",
        "namespace {ns} exceeded its resource quota",
    ],
    "node_infra": [
        "{node} is NotReady",
        "disk almost full on {node}",
        "clock skew detected on {node}",
        "too many open files on {node}",
        "RAID array degraded on {node}",
        "network interface flapping on {node}",
        "kubelet down on {node}",
        "conntrack table full on {node}",
        "running out of inodes on {node}",
        "{node} keeps flapping between ready and not ready",
    ],
    "monitoring_alerting": [
        "alerts fired but nobody got paged",
        "alertmanager failing to send notifications",
        "prometheus targets for {svc} are down",
        "prometheus remote write is falling behind",
        "watchdog heartbeat alert missing",
        "prometheus config reload failed",
        "prometheus rule evaluation failures",
        "grafana shows no data for {svc}",
        "prometheus not ingesting samples",
        "alertmanager cluster config is inconsistent",
    ],
    "other": [
        "the printer on floor {n} is jammed",
        "can I get a new monitor",
        "my laptop battery drains fast",
        "where is the travel policy",
        "keyboard keys are sticking",
        "how do I book a meeting room",
        "new laptop request for a starter",
        "my headset microphone doesn't work",
        "update my phone number in the company directory",
        "the projector in meeting room {n} won't turn on",
    ],
}

OPENERS = ["", "", "", "Hi, ", "Hello team, ", "Hey - ", "Good morning, ", "Urgent: ", "Quick one: ", "FYI "]
CLOSERS = ["", "", "", " Thanks.", " Thanks!", " Please help.", " asap please", " Regards, {name}", " - {name}",
           " This is blocking my work.", " Can someone look?"]
NAMES = ["Alex", "Priya", "Sam", "Jordan", "Mei", "Omar", "Lena", "Diego", "Aisha", "Tom"]


def _noise(text: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.15:
        text = text.lower()
    elif r < 0.2:
        text = text.upper()
    if rng.random() < 0.15 and len(text) > 10:  # one dropped character
        i = rng.randrange(len(text))
        text = text[:i] + text[i + 1:]
    if rng.random() < 0.1:
        text = text.replace(" you", " u").replace("please", "pls")
    return text


def _fill(template: str, rng: random.Random) -> str:
    out = template
    for k, vals in SLOTS.items():
        out = out.replace("{" + k + "}", rng.choice(vals))
    return out


def generate(per_intent: int = 220, val_templates: int = 2, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Return (train, val). The last `val_templates` cores of each intent only appear in val."""
    rng = random.Random(seed)
    train, val = [], []
    for intent, cores in CORES.items():
        tr_cores, va_cores = cores[:-val_templates], cores[-val_templates:]
        for split, pool, n in (("train", tr_cores, per_intent), ("val", va_cores, per_intent // 5)):
            for _ in range(n):
                core = _fill(rng.choice(pool), rng)
                text = rng.choice(OPENERS) + core + rng.choice(CLOSERS).replace("{name}", rng.choice(NAMES))
                (train if split == "train" else val).append({"intent": intent, "text": _noise(text, rng)})
    rng.shuffle(train)
    return train, val

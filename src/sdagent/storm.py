"""Incident-storm detection on a ticket stream, evaluated on injected storms with known start times.

Why injected: the free mindweave sample has no outage tickets and UCI has no text, so
there is no public labelled storm. The stream is synthetic and labelled as such:
- background: Poisson arrivals with a working-hours pattern (about 45 tickets per weekday),
  texts drawn from the template generator across all intents;
- storms: 10-60 tickets in 20-90 minutes about one failing service (same intent, same
  system named), on top of the background;
- decoys: volume surges with *mixed* topics (Monday-morning backlog). A good detector
  must not fire on these.
Thresholds are chosen on dev seeds and reported on separate test seeds.

Signals, evaluated every 5 minutes on the last 30 minutes:
- volume: Poisson tail probability of the window count, where the expected count is the mean of
  the same hour on the previous 7 days of the same day type (weekday or weekend);
- topic cluster: size and share of the largest HDBSCAN cluster of window embeddings;
- PSI of the window's router-intent mix against the trailing 7 days;
- cosine drift of the window centroid from the trailing 7-day centroid.
Rules compared (apply()): volume alone, cluster alone, volume AND PSI, volume AND drift.
Grouping: the largest cluster becomes one parent P1 with its tickets as children.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson
from sklearn.cluster import HDBSCAN

from .ticketgen import CORES, NAMES, OPENERS, SLOTS, _fill, _noise

STORM_TOPICS = [
    ("vpn_issue", ["VPN won't connect from {place}", "VPN keeps disconnecting", "is the VPN down? several people can't connect",
                   "VPN error 809", "can't connect to the VPN, it hangs on connecting", "remote access drops every few minutes"]),
    ("sso_lockout", ["SSO login page shows an error for everyone", "can't sign in to {app}, SSO fails",
                     "single sign-on is down", "login portal not loading", "SSO redirect loop when opening {app}"]),
    ("cert_error", ["NET::ERR_CERT_DATE_INVALID on the {site}", "the {site} certificate seems expired",
                    "browser says the connection is not private on the {site}", "certificate warning on the {site}"]),
    ("dashboard_issue", ["the {dash} dashboard shows old data", "DASHBOARD_REFRESH_FAILED on the {dash} dashboard",
                         "{dash} dashboard is not loading", "charts are empty on the {dash} dashboard"]),
    ("k8s_workload", ["{svc} pods are in CrashLoopBackOff", "{svc} is returning 503s", "{svc} keeps timing out",
                      "deployment {svc} has only 1 of {n} replicas ready"]),
]


@dataclass
class Ticket:
    t: float           # minutes since stream start
    text: str
    storm_id: int      # -1 background, -2 decoy surge, >=0 storm


def _text(intent_templates, rng, fixed: dict | None = None) -> str:
    tpl = rng.choice(intent_templates)
    for k, v in (fixed or {}).items():
        tpl = tpl.replace("{" + k + "}", v)
    return _noise(rng.choice(OPENERS) + _fill(tpl, rng) + rng.choice(["", " Thanks.", f" - {rng.choice(NAMES)}"]), rng)


def make_stream(seed: int, days: int = 14, n_storms: int = 6, n_decoys: int = 4) -> tuple[list[Ticket], list[dict]]:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    intents = list(CORES)
    tickets: list[Ticket] = []
    for minute in range(days * 24 * 60):
        day, hour = divmod(minute // 60, 24)
        weekday = day % 7 < 5
        rate_h = (5.0 if 8 <= hour < 18 else 0.6) * (1.0 if weekday else 0.25)
        for _ in range(nrng.poisson(rate_h / 60)):
            it = rng.choice(intents)
            tickets.append(Ticket(minute + rng.random(), _text(CORES[it], rng), -1))
    storms = []
    # Storms and decoys start after day 7 so the trailing baseline exists, during working hours.
    starts = sorted(rng.sample([d * 1440 + h * 60 for d in range(7, days) if d % 7 < 5 for h in range(8, 17)],
                               n_storms + n_decoys))
    rng.shuffle(starts)
    for sid, start in enumerate(starts[:n_storms]):
        topic, tpls = rng.choice(STORM_TOPICS)
        fixed = {k: rng.choice(v) for k, v in SLOTS.items()}  # one failing system
        size, dur = rng.randint(10, 60), rng.randint(20, 90)
        for _ in range(size):
            tickets.append(Ticket(start + rng.random() * dur, _text(tpls, rng, fixed), sid))
        storms.append({"storm_id": sid, "start": start, "duration": dur, "size": size, "topic": topic})
    for start in starts[n_storms:]:
        for _ in range(rng.randint(25, 50)):
            it = rng.choice(intents)
            tickets.append(Ticket(start + rng.random() * 60, _text(CORES[it], rng), -2))
    tickets.sort(key=lambda x: x.t)
    return tickets, storms


@dataclass
class Params:
    rule: str = "cluster"          # volume | cluster | psi | drift
    window: int = 30
    step: int = 5
    p_volume: float = 1e-3         # Poisson tail probability that makes volume surprising
    min_cluster_share: float = 0.35
    psi: float = 0.25
    drift: float = 0.05
    min_cluster_size: int = 6


def _psi(window_counts: np.ndarray, base_counts: np.ndarray, eps: float = 1e-3) -> float:
    a = window_counts / max(window_counts.sum(), 1) + eps
    b = base_counts / max(base_counts.sum(), 1) + eps
    return float(np.sum((a - b) * np.log(a / b)))


def signal_at(t: int, times: np.ndarray, emb: np.ndarray, intents: np.ndarray, n_intents: int,
              window: int = 30, min_cluster_size: int = 6) -> dict | None:
    """Signals for the window [t - window, t), using only tickets before t (usable online).

    Expected volume = mean count in the same hour-of-day on the previous 7 days of the
    same day type (weekday/weekend), scaled to the window.
    """
    lo = t - window
    idx = np.where((times >= lo) & (times < t))[0]
    if len(idx) < min_cluster_size:
        return None
    day_of = (times // 1440).astype(int)
    hod = ((times % 1440) // 60).astype(int)
    d, h = int(lo // 1440), int((lo % 1440) // 60)
    weekday = d % 7 < 5
    ref_days = [x for x in range(d - 7, d) if (x % 7 < 5) == weekday]
    ref = np.isin(day_of, ref_days) & (hod == h)
    expected = max(ref.sum() / max(len(ref_days), 1), 0.25) * window / 60
    p_vol = float(poisson.sf(len(idx) - 1, expected))
    labels = HDBSCAN(min_cluster_size=min_cluster_size, metric="cosine", copy=True).fit_predict(emb[idx])
    if (labels >= 0).any():
        top = np.bincount(labels[labels >= 0]).argmax()
        members = idx[labels == top]
    else:
        members = idx[:0]
    base = np.where((times < lo) & (times >= lo - 7 * 1440))[0]
    c_w, c_b = emb[idx].mean(0), emb[base].mean(0)
    drift = 1 - float(c_w @ c_b / (np.linalg.norm(c_w) * np.linalg.norm(c_b)))
    psi = _psi(np.bincount(intents[idx], minlength=n_intents), np.bincount(intents[base], minlength=n_intents))
    return {"t": t, "lo": lo, "n": len(idx), "expected": expected, "p_volume": p_vol,
            "cluster_size": len(members), "share": len(members) / len(idx), "members": members.tolist(),
            "window": idx.tolist(), "psi": psi, "drift": drift}


def signals(times: np.ndarray, emb: np.ndarray, intents: np.ndarray, n_intents: int, days: int,
            window: int = 30, step: int = 5, min_cluster_size: int = 6) -> list[dict]:
    """signal_at every `step` minutes from day 7 to the end of the stream."""
    out = []
    for t in range(7 * 1440, days * 1440, step):
        s = signal_at(t, times, emb, intents, n_intents, window, min_cluster_size)
        if s is not None:
            out.append(s)
    return out


def apply(sig: list[dict], p: Params) -> list[dict]:
    """Rules: volume (count surprise only), cluster (a tight topic burst, no volume test),
    psi / drift (volume surprise AND distribution shift)."""
    alarms = []
    for s in sig:
        vol = s["p_volume"] <= p.p_volume
        ok = {"volume": vol,
              "cluster": s["cluster_size"] >= p.min_cluster_size and s["share"] >= p.min_cluster_share,
              "psi": vol and s["psi"] >= p.psi,
              "drift": vol and s["drift"] >= p.drift}[p.rule]
        if not ok:
            continue
        members = s["members"] or s["window"]
        if alarms and alarms[-1]["t"] >= s["lo"]:
            alarms[-1]["members"] = sorted(set(alarms[-1]["members"]) | set(members))
            continue
        alarms.append({"t": s["t"], "members": list(members)})
    return alarms


def score(tickets: list[Ticket], storms: list[dict], alarms: list[dict], days: int) -> dict:
    sid = np.array([x.storm_id for x in tickets])
    detected, delays, precisions, recalls, false_alarms = set(), [], [], [], 0
    for a in alarms:
        m = np.array(a["members"])
        ids, counts = np.unique(sid[m], return_counts=True)
        real = [(i, c) for i, c in zip(ids, counts, strict=True) if i >= 0]
        if not real:
            false_alarms += 1
            continue
        s, c = max(real, key=lambda x: x[1])
        st = next(x for x in storms if x["storm_id"] == s)
        if s not in detected:
            delays.append(a["t"] - st["start"])
        detected.add(s)
        precisions.append(c / len(m))
        recalls.append(c / st["size"])
    weeks = (days - 7) / 7
    return {"storms": len(storms), "detected": len(detected),
            "median_delay_min": float(np.median(delays)) if delays else None,
            "false_alarms": false_alarms, "false_alarms_per_week": round(false_alarms / weeks, 2),
            "grouping_precision": round(float(np.mean(precisions)), 3) if precisions else None,
            "grouping_recall": round(float(np.mean(recalls)), 3) if recalls else None}

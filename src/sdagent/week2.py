"""Week 2 experiments: SLA breach, time-to-resolution survival, and tabular routing.

All models use the same time-ordered split and the same creation-time features.
The test set is the latest 20% of incidents; validation is the tail of the
remaining 80% and is used only for early stopping and temperature scaling.
"""

from __future__ import annotations

import json
import warnings
from datetime import UTC, datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.metrics import average_precision_score, roc_auc_score

from . import nets
from .data import ROOT, load_uci_events, uci_incidents
from .features import (
    CAT_COLS,
    NUM_COLS,
    CatEncoder,
    NumScaler,
    add_features,
    three_way_split,
)
from .metrics import expected_calibration_error, macro_f1, top_k_accuracy

SEEDS = [0, 1, 2]
BIN_EDGES_H = np.array([0, 1, 2, 4, 8, 16, 24, 48, 72, 96, 168, 336, 504, 720, 1440, np.inf])
EVAL_TIMES_H = np.array([4, 24, 96, 336])


def _r(x: float) -> float:
    return round(float(x), 4)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def prepare():
    events = load_uci_events()
    inc = add_features(uci_incidents(events, new_only=True), events)
    data_end = events.sys_updated_at.max()
    inc["event"] = inc.resolved_at.notna().astype(int)
    inc["duration_h"] = np.where(
        inc.event == 1, inc.hours_to_resolve, (data_end - inc.opened_at).dt.total_seconds() / 3600
    ).clip(min=1e-3)
    inc["breach"] = (~inc.label_made_sla).astype(int)
    tr, va, te = three_way_split(inc)
    enc, sc = CatEncoder().fit(tr), NumScaler().fit(tr)

    def tensors(df):
        return torch.tensor(enc.transform(df)), torch.tensor(sc.transform(df), dtype=torch.float32)

    return tr, va, te, enc, tensors


def lgb_frame(df: pd.DataFrame, enc: CatEncoder) -> pd.DataFrame:
    x = pd.DataFrame(enc.transform(df), columns=CAT_COLS, index=df.index)
    for c in NUM_COLS:
        x[c] = df[c].to_numpy()
    return x


# ---------------------------------------------------------------- routing

def routing(tr, va, te, enc, tensors) -> dict:
    classes = np.sort(tr.label_group.dropna().unique())
    cidx = {c: i for i, c in enumerate(classes)}

    def yidx(df):
        return df.label_group.map(cidx).fillna(-1).astype(int).to_numpy()

    y_te = te.label_group.fillna("__none__").to_numpy()
    out: dict = {"n_classes_train": len(classes),
                 "test_rows_group_unseen_in_train": int((yidx(te) < 0).sum())}

    def score(proba):
        pred = classes[proba.argmax(1)]
        return {"macro_f1": _r(macro_f1(y_te, pred)), "accuracy": _r(np.mean(pred == y_te)),
                "top2_accuracy": _r(top_k_accuracy(y_te, proba, classes, 2)),
                "ece": _r(expected_calibration_error(y_te, proba, classes))}

    # Baselines on this exact test set.
    prior = tr.label_group.value_counts(normalize=True).reindex(classes).fillna(0).to_numpy()
    out["majority_prior"] = score(np.tile(prior, (len(te), 1)))
    ct = pd.crosstab(tr.category, tr.label_group).reindex(columns=classes, fill_value=0)
    sm = (ct + prior) / (ct.sum(1).to_numpy()[:, None] + 1)
    p_cat = sm.reindex(te.category).fillna(pd.Series(prior, index=classes)).to_numpy()
    out["category_lookup"] = score(p_cat)

    # LightGBM multiclass, temperature-scaled on validation.
    trm, vam = yidx(tr) >= 0, yidx(va) >= 0
    xtr, xva, xte = lgb_frame(tr, enc), lgb_frame(va, enc), lgb_frame(te, enc)
    # Default settings stop after 2 trees (high-cardinality IDs overfit at once). These regularised
    # settings were chosen from 3 candidates by validation log loss only; see README.
    clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=7, min_child_samples=50,
                             cat_smooth=100, min_data_per_group=200, cat_l2=20, max_cat_threshold=16,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(xtr[trm], yidx(tr)[trm], eval_X=xva[vam], eval_y=yidx(va)[vam],
                categorical_feature=CAT_COLS, callbacks=[lgb.early_stopping(50, verbose=False)])
    # LightGBM only knows classes it saw; expand to the full class list.
    def full_logits(x):
        raw = clf.predict(x, raw_score=True)
        z = np.full((len(x), len(classes)), -30.0)
        z[:, clf.classes_] = raw
        return z
    z_va, z_te = full_logits(xva), full_logits(xte)
    t = nets.fit_temperature(z_va, yidx(va))
    out["lightgbm"] = {"uncalibrated": score(_softmax(z_te)), "temperature": _r(t),
                       "calibrated": score(_softmax(z_te / t)), "best_iteration": int(clf.best_iteration_)}

    # PyTorch embedding MLP, 3 seeds.
    xc_tr, xn_tr = tensors(tr)
    xc_va, xn_va = tensors(va)
    xc_te, xn_te = tensors(te)
    ytr, yva = torch.tensor(yidx(tr)), torch.tensor(yidx(va))
    def ce(logits, y):
        return torch.nn.functional.cross_entropy(logits[y >= 0], y[y >= 0])
    runs = []
    for s in SEEDS:
        torch.manual_seed(s)
        m = nets.Net(enc.cardinalities(), len(NUM_COLS), len(classes))
        m, _ = nets.fit(m, ce, (xc_tr, xn_tr, ytr), (xc_va, xn_va, yva), seed=s)
        with torch.no_grad():
            zv, zt = m(xc_va, xn_va).numpy(), m(xc_te, xn_te).numpy()
        t = nets.fit_temperature(zv, yidx(va))
        runs.append({"seed": s, "temperature": _r(t), "uncalibrated": score(_softmax(zt)),
                     "calibrated": score(_softmax(zt / t))})
    out["torch_mlp"] = {"runs": runs, "mean_calibrated": {
        k: _r(np.mean([r["calibrated"][k] for r in runs])) for k in runs[0]["calibrated"]}}
    return out


# ---------------------------------------------------------------- SLA breach

def breach(tr, va, te, enc, tensors) -> dict:
    y = te.breach.to_numpy()

    def score(p):
        p2 = np.stack([1 - p, p], 1)
        return {"roc_auc": _r(roc_auc_score(y, p)), "pr_auc": _r(average_precision_score(y, p)),
                "brier": _r(np.mean((p - y) ** 2)), "ece": _r(expected_calibration_error(y, p2, [0, 1]))}

    out: dict = {"test_breach_rate": _r(y.mean())}
    rate = tr.groupby("priority").breach.mean()
    out["priority_rate"] = score(te.priority.map(rate).fillna(tr.breach.mean()).to_numpy())

    xtr, xva, xte = lgb_frame(tr, enc), lgb_frame(va, enc), lgb_frame(te, enc)

    def fit_lgb(cols):
        clf = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
        clf.fit(xtr[cols], tr.breach, eval_X=xva[cols], eval_y=va.breach,
                categorical_feature=[c for c in CAT_COLS if c in cols],
                callbacks=[lgb.early_stopping(50, verbose=False)])
        return clf

    clf = fit_lgb(list(xtr.columns))
    out["lightgbm"] = score(clf.predict_proba(xte)[:, 1])
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=xtr.columns)
    out["lightgbm_top_features_by_gain"] = (imp / imp.sum()).sort_values(ascending=False).head(6).round(3).to_dict()
    # Queue depth dominates. It is known at creation, but it could also stand in for a time trend,
    # so report the model without it and queue depth on its own.
    no_q = [c for c in xtr.columns if c != "queue_depth_log"]
    out["ablation_lightgbm_without_queue_depth"] = score(fit_lgb(no_q).predict_proba(xte[no_q])[:, 1])
    out["ablation_queue_depth_alone_auc"] = _r(roc_auc_score(y, te.queue_depth_log))

    xc_tr, xn_tr = tensors(tr)
    xc_va, xn_va = tensors(va)
    xc_te, xn_te = tensors(te)
    def bce(logits, t):
        return torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0], t)
    runs = []
    for s in SEEDS:
        torch.manual_seed(s)
        m = nets.Net(enc.cardinalities(), len(NUM_COLS), 1)
        m, _ = nets.fit(m, bce, (xc_tr, xn_tr, torch.tensor(tr.breach.to_numpy(), dtype=torch.float32)),
                        (xc_va, xn_va, torch.tensor(va.breach.to_numpy(), dtype=torch.float32)), seed=s)
        with torch.no_grad():
            p = torch.sigmoid(m(xc_te, xn_te)[:, 0]).numpy()
        runs.append({"seed": s, **score(p)})
    out["torch_mlp"] = {"runs": runs, "mean": {k: _r(np.mean([r[k] for r in runs])) for k in runs[0] if k != "seed"}}
    return out


# ---------------------------------------------------------------- survival

def integrated_brier(surv_at: np.ndarray, times: np.ndarray, durations: np.ndarray, events: np.ndarray,
                     cens_km: KaplanMeierFitter) -> tuple[float, list[float]]:
    """IPCW Brier score at each time, averaged (Graf et al., 1999). surv_at: (n, len(times))."""
    def g(t):
        return np.clip(cens_km.survival_function_at_times(t).to_numpy(), 1e-6, None)
    scores = []
    for j, t in enumerate(times):
        s = surv_at[:, j]
        died = (durations <= t) & (events == 1)
        alive = durations > t
        w_died = np.where(died, 1 / g(np.minimum(durations, t) - 1e-9), 0)
        w_alive = np.where(alive, 1 / g(np.full_like(durations, t)), 0)
        scores.append(float(np.mean(w_died * s**2 + w_alive * (1 - s) ** 2)))
    return float(np.mean(scores)), [_r(x) for x in scores]


def survival(tr, va, te, enc, tensors) -> dict:
    d_te, e_te = te.duration_h.to_numpy(), te.event.to_numpy()
    cens = KaplanMeierFitter().fit(tr.duration_h, 1 - tr.event)
    out: dict = {"eval_times_h": EVAL_TIMES_H.tolist(), "test_censored_share": _r(1 - e_te.mean()),
                 "test_median_hours": _r(np.median(d_te))}

    def score(surv_at, risk):
        ibs, per_t = integrated_brier(surv_at, EVAL_TIMES_H, d_te, e_te, cens)
        # concordance_index expects higher score = longer survival.
        return {"c_index": _r(concordance_index(d_te, -risk, e_te)), "ibs": _r(ibs), "brier_at_times": per_t}

    km = KaplanMeierFitter().fit(tr.duration_h, tr.event)
    s_km = km.survival_function_at_times(EVAL_TIMES_H).to_numpy()
    out["kaplan_meier_no_features"] = score(np.tile(s_km, (len(te), 1)), np.zeros(len(te)))

    # Cox PH on low-cardinality fields plus numerics (high-cardinality IDs would not converge).
    cox_cats = ["priority", "impact", "urgency", "contact_type", "knowledge", "category"]
    def cox_frame(df, cols=None):
        x = pd.get_dummies(df[cox_cats].fillna("missing").astype(str), drop_first=True, dtype=float)
        x = x.reindex(columns=cols, fill_value=0.0) if cols is not None else x
        return pd.concat([x, df[NUM_COLS].astype(float)], axis=1)
    xtr = cox_frame(tr)
    keep = [c for c in xtr.columns[:-len(NUM_COLS)] if xtr[c].sum() >= 20]
    xtr = cox_frame(tr, keep)
    cph = CoxPHFitter(penalizer=0.1).fit(pd.concat([xtr, tr[["duration_h", "event"]]], axis=1),
                                         duration_col="duration_h", event_col="event")
    xte = cox_frame(te, keep)
    s_cox = cph.predict_survival_function(xte, times=EVAL_TIMES_H).T.to_numpy()
    out["cox_ph"] = score(s_cox, cph.predict_partial_hazard(xte).to_numpy())

    # Discrete-time hazard network, 3 seeds.
    def bins(df):
        return torch.tensor(np.searchsorted(BIN_EDGES_H, df.duration_h.to_numpy(), side="right") - 1)
    xc_tr, xn_tr = tensors(tr)
    xc_va, xn_va = tensors(va)
    xc_te, xn_te = tensors(te)
    n_bins = len(BIN_EDGES_H) - 1
    col = [int(np.where(BIN_EDGES_H == t)[0][0]) - 1 for t in EVAL_TIMES_H]  # bin ending at t
    runs = []
    for s in SEEDS:
        torch.manual_seed(s)
        m = nets.Net(enc.cardinalities(), len(NUM_COLS), n_bins)
        m, _ = nets.fit(m, nets.hazard_loss,
                        (xc_tr, xn_tr, bins(tr), torch.tensor(tr.event.to_numpy())),
                        (xc_va, xn_va, bins(va), torch.tensor(va.event.to_numpy())), seed=s)
        with torch.no_grad():
            surv = nets.survival_curve(m(xc_te, xn_te)).numpy()
        widths = np.diff(BIN_EDGES_H[:-1])  # expected time up to the last finite edge
        exp_t = (np.concatenate([np.ones((len(surv), 1)), surv[:, :-2]], 1) * widths).sum(1)
        res = score(surv[:, col], -exp_t)
        # Survival model as a breach scorer: P(still open at 96 h).
        res["breach_auc_from_P_open_at_96h"] = _r(roc_auc_score(te.breach, surv[:, col[2]]))
        runs.append({"seed": s, **res})
    out["discrete_hazard_net"] = {"runs": runs, "mean": {
        k: _r(np.mean([r[k] for r in runs])) for k in ("c_index", "ibs", "breach_auc_from_P_open_at_96h")}}
    return out


def run() -> str:
    tr, va, te, enc, tensors = prepare()
    report = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "population": "UCI incidents whose first logged event is New",
        "split": {"train": len(tr), "val": len(va), "test": len(te),
                  "test_period": f"{te.opened_at.min():%Y-%m-%d} to {te.opened_at.max():%Y-%m-%d}"},
        "features": {"categorical": CAT_COLS, "numeric": NUM_COLS},
        "routing": routing(tr, va, te, enc, tensors),
        "sla_breach": breach(tr, va, te, enc, tensors),
        "survival": survival(tr, va, te, enc, tensors),
    }
    out = ROOT / "reports" / "eval_week2.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return str(out)

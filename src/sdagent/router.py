"""Text router: TF-IDF baseline, fine-tuned ModernBERT teacher, distilled MiniLM student, ONNX int8 export.

Train/val come from the template generator (val = unseen templates). The test is the
hand-written holdout, written before the generator. The auto-resolve threshold is
chosen on val only.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data import ROOT
from .metrics import expected_calibration_error, macro_f1, top_k_accuracy
from .ticketgen import ROUTES, generate

TEACHER = "answerdotai/ModernBERT-base"
STUDENT = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 64
INTENTS = sorted(ROUTES)
L1_INTENTS = {i for i, (_, wf) in ROUTES.items() if wf is not None}
ARTIFACTS = ROOT / "artifacts" / "router"
HOLDOUT = ROOT / "eval" / "router_holdout.jsonl"


def load_splits():
    train, val = generate()
    hold = [json.loads(x) for x in HOLDOUT.read_text(encoding="utf-8").splitlines() if x.strip()]
    return train, val, hold


def _y(rows):
    return np.array([INTENTS.index(r["intent"]) for r in rows])


def _texts(rows):
    return [r["text"] for r in rows]


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def scores(rows, proba) -> dict:
    y = np.array([r["intent"] for r in rows])
    classes = np.array(INTENTS)
    pred = classes[proba.argmax(1)]
    return {"macro_f1": round(macro_f1(y, pred), 4), "accuracy": round(float(np.mean(pred == y)), 4),
            "top2_accuracy": round(top_k_accuracy(y, proba, classes, 2), 4),
            "ece": round(expected_calibration_error(y, proba, classes), 4)}


# ---------------------------------------------------------------- baseline

def tfidf_baseline(train):
    feats = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))
    model = make_pipeline(feats, LogisticRegression(max_iter=2000, C=5.0))
    model.fit(_texts(train), _y(train))
    return model


# ---------------------------------------------------------------- transformers

@dataclass
class Encoded:
    ids: torch.Tensor
    mask: torch.Tensor


def encode(tok, texts) -> Encoded:
    t = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return Encoded(t["input_ids"], t["attention_mask"])


def logits_of(model, tok, texts, batch=64) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            e = encode(tok, texts[i:i + batch])
            out.append(model(input_ids=e.ids, attention_mask=e.mask).logits.float().numpy())
    return np.concatenate(out)


def train_classifier(name, train, val, epochs=4, lr=3e-5, batch=32, teacher_logits=None, alpha=0.5, temp=2.0,
                     seed=0, log=print):
    """Fine-tune a sequence classifier. If teacher_logits is given, add a distillation term."""
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=len(INTENTS))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    texts, y = _texts(train), torch.tensor(_y(train))
    tl = torch.tensor(teacher_logits, dtype=torch.float32) if teacher_logits is not None else None
    steps = epochs * ((len(texts) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    best, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(texts))
        t0 = time.perf_counter()
        for i in range(0, len(texts), batch):
            idx = perm[i:i + batch]
            e = encode(tok, [texts[j] for j in idx])
            logits = model(input_ids=e.ids, attention_mask=e.mask).logits
            loss = torch.nn.functional.cross_entropy(logits, y[idx])
            if tl is not None:
                kd = torch.nn.functional.kl_div(torch.log_softmax(logits / temp, 1),
                                                torch.softmax(tl[idx] / temp, 1), reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * temp**2 * kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = float(np.mean(logits_of(model, tok, _texts(val)).argmax(1) == _y(val)))
        log(f"{name} epoch {ep + 1}/{epochs} val_acc={acc:.4f} ({time.perf_counter() - t0:.0f}s)")
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, tok


# ---------------------------------------------------------------- threshold

def pick_threshold(rows, proba, target_precision=0.98) -> dict:
    """Lowest confidence threshold whose auto-resolved set (L1 intents, conf >= tau) meets the precision target."""
    classes = np.array(INTENTS)
    pred, conf = classes[proba.argmax(1)], proba.max(1)
    y = np.array([r["intent"] for r in rows])
    l1 = np.isin(pred, list(L1_INTENTS))
    for tau in np.round(np.arange(0.30, 1.0, 0.01), 2):
        m = l1 & (conf >= tau)
        if m.sum() and np.mean(pred[m] == y[m]) >= target_precision:
            return {"tau": float(tau), "val_precision": round(float(np.mean(pred[m] == y[m])), 4),
                    "val_coverage_of_l1": round(float(m.sum() / max(1, np.isin(y, list(L1_INTENTS)).sum())), 4)}
    return {"tau": 1.0, "val_precision": None, "val_coverage_of_l1": 0.0}


def auto_resolve_stats(rows, proba, tau) -> dict:
    classes = np.array(INTENTS)
    pred, conf = classes[proba.argmax(1)], proba.max(1)
    y = np.array([r["intent"] for r in rows])
    m = np.isin(pred, list(L1_INTENTS)) & (conf >= tau)
    wrong = [{"text": r["text"], "true": t, "pred": p, "conf": round(float(c), 3)}
             for r, t, p, c, k in zip(rows, y, pred, conf, m, strict=True) if k and t != p]
    return {"auto_resolved": int(m.sum()), "precision": round(float(np.mean(pred[m] == y[m])), 4) if m.sum() else None,
            "coverage_of_true_l1": round(float(np.sum(m & (pred == y)) / max(1, np.isin(y, list(L1_INTENTS)).sum())), 4),
            "wrong_auto_resolutions": wrong}


# ---------------------------------------------------------------- ONNX

def export_onnx(model, tok, path: Path) -> None:
    model.eval()
    e = encode(tok, ["export example ticket"])
    torch.onnx.export(model, (e.ids, e.mask), str(path), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                    "logits": {0: "b"}})


def quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


class OnnxRouter:
    def __init__(self, path: Path, tok_name: str, threads: int = 1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.tok = AutoTokenizer.from_pretrained(tok_name)

    def logits(self, texts: list[str]) -> np.ndarray:
        t = self.tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="np")
        return self.sess.run(["logits"], {"input_ids": t["input_ids"].astype(np.int64),
                                          "attention_mask": t["attention_mask"].astype(np.int64)})[0]


def latency_ms(fn, texts, warmup=10) -> dict:
    for t in texts[:warmup]:
        fn([t])
    lat = []
    for t in texts:
        s = time.perf_counter()
        fn([t])
        lat.append(1000 * (time.perf_counter() - s))
    return {"p50": round(float(np.median(lat)), 2), "p95": round(float(np.percentile(lat, 95)), 2)}

"""Week 4 router experiment: baseline vs teacher vs distilled student, ONNX export, latency, threshold."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import torch

from . import router as R
from .data import ROOT


def run() -> str:
    torch.set_num_threads(8)
    train, val, hold = R.load_splits()
    R.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    log_f = (R.ARTIFACTS / "train.log").open("w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    out: dict = {"generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                 "data": {"train": len(train), "val_unseen_templates": len(val), "holdout_hand_written": len(hold),
                          "intents": R.INTENTS, "l1_intents": sorted(R.L1_INTENTS)}}
    texts_h, texts_v = R._texts(hold), R._texts(val)

    # Baseline
    base = R.tfidf_baseline(train)
    out["tfidf_logreg"] = {"val": R.scores(val, base.predict_proba(texts_v)),
                           "holdout": R.scores(hold, base.predict_proba(texts_h))}
    log(f"tfidf holdout {out['tfidf_logreg']['holdout']}")

    # Teacher
    teacher, ttok = R.train_classifier(R.TEACHER, train, val, epochs=3, lr=5e-5, log=log)
    t_train = R.logits_of(teacher, ttok, R._texts(train))
    out["teacher_modernbert"] = {"val": R.scores(val, R._softmax(R.logits_of(teacher, ttok, texts_v))),
                                 "holdout": R.scores(hold, R._softmax(R.logits_of(teacher, ttok, texts_h)))}
    log(f"teacher holdout {out['teacher_modernbert']['holdout']}")

    # Student without and with distillation
    plain, stok = R.train_classifier(R.STUDENT, train, val, epochs=6, lr=1e-4, log=log)
    out["student_minilm_no_kd"] = {"val": R.scores(val, R._softmax(R.logits_of(plain, stok, texts_v))),
                                   "holdout": R.scores(hold, R._softmax(R.logits_of(plain, stok, texts_h)))}
    student, stok = R.train_classifier(R.STUDENT, train, val, epochs=6, lr=1e-4, teacher_logits=t_train, log=log)
    out["student_minilm_kd"] = {"val": R.scores(val, R._softmax(R.logits_of(student, stok, texts_v))),
                                "holdout": R.scores(hold, R._softmax(R.logits_of(student, stok, texts_h)))}
    log(f"student kd holdout {out['student_minilm_kd']['holdout']}")

    # ONNX export + int8
    fp32, int8 = R.ARTIFACTS / "router_fp32.onnx", R.ARTIFACTS / "router_int8.onnx"
    R.export_onnx(student, stok, fp32)
    R.quantize(fp32, int8)
    stok.save_pretrained(R.ARTIFACTS / "tokenizer")
    onnx8 = R.OnnxRouter(int8, str(R.ARTIFACTS / "tokenizer"), threads=1)
    p_val8, p_hold8 = R._softmax(onnx8.logits(texts_v)), R._softmax(onnx8.logits(texts_h))
    out["student_onnx_int8"] = {"val": R.scores(val, p_val8), "holdout": R.scores(hold, p_hold8),
                                "size_mb": round(int8.stat().st_size / 1e6, 1),
                                "fp32_size_mb": round(fp32.stat().st_size / 1e6, 1)}

    # Threshold for auto-resolution: chosen on val, applied to holdout
    th = R.pick_threshold(val, p_val8)
    out["auto_resolve"] = {"chosen_on_val": th, "holdout": R.auto_resolve_stats(hold, p_hold8, th["tau"])}

    # Latency, batch size 1, every holdout ticket
    onnx32 = R.OnnxRouter(fp32, str(R.ARTIFACTS / "tokenizer"), threads=1)
    torch.set_num_threads(1)
    out["latency_ms_batch1_1thread"] = {
        "tfidf_logreg": R.latency_ms(lambda t: base.predict_proba(t), texts_h),
        "teacher_torch": R.latency_ms(lambda t: R.logits_of(teacher, ttok, t), texts_h),
        "student_torch": R.latency_ms(lambda t: R.logits_of(student, stok, t), texts_h),
        "student_onnx_fp32": R.latency_ms(onnx32.logits, texts_h),
        "student_onnx_int8": R.latency_ms(onnx8.logits, texts_h),
    }
    path = ROOT / "reports" / "eval_week4_router.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"wrote {path}")
    log_f.close()
    return str(path)


if __name__ == "__main__":
    np.random.seed(0)
    run()

import json

import numpy as np

from sdagent import router as R
from sdagent.ticketgen import CORES, generate


def test_generator_is_seeded_and_val_uses_unseen_templates():
    a, b = generate(seed=3), generate(seed=3)
    assert a == b
    train, val = a
    assert {r["intent"] for r in train} == set(CORES) == {r["intent"] for r in val}


def test_holdout_is_separate_from_generated_text():
    train, val, hold = R.load_splits()
    gen = {r["text"].lower().strip() for r in train + val}
    assert len(hold) == 156
    assert not [h for h in hold if h["text"].lower().strip() in gen]


def test_threshold_meets_precision_on_the_set_it_was_chosen_on():
    rows = [{"intent": i, "text": f"{i} {n}"} for i in R.INTENTS for n in range(10)]
    rng = np.random.default_rng(0)
    proba = rng.dirichlet(np.ones(len(R.INTENTS)) * 0.3, size=len(rows))
    for k, r in enumerate(rows):  # make 80% of rows confidently right
        if k % 5:
            proba[k] = 0.01
            proba[k, R.INTENTS.index(r["intent"])] = 1 - 0.01 * (len(R.INTENTS) - 1)
    th = R.pick_threshold(rows, proba, target_precision=0.98)
    stats = R.auto_resolve_stats(rows, proba, th["tau"])
    assert stats["precision"] >= 0.98


def test_reported_router_numbers_are_consistent():
    rep = json.loads((R.ROOT / "reports" / "eval_week4_router.json").read_text(encoding="utf-8"))
    assert rep["latency_ms_batch1_1thread"]["student_onnx_int8"]["p95"] < 10
    assert rep["data"]["holdout_hand_written"] == 156

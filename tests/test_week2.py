import math

import numpy as np
import pandas as pd
import pytest
import torch

from sdagent import nets
from sdagent.features import queue_depth, three_way_split


def test_hazard_loss_matches_hand_computation():
    # Two bins, h = sigmoid(0) = 0.5 everywhere.
    logits = torch.zeros(3, 2)
    bins = torch.tensor([0, 1, 1])
    event = torch.tensor([1, 1, 0])
    # row0: event in bin0 -> log .5 ; row1: survive bin0, event bin1 -> 2 log .5 ; row2: censored in bin1 -> 2 log .5
    expected = -(math.log(0.5) + 2 * math.log(0.5) + 2 * math.log(0.5)) / 3
    assert float(nets.hazard_loss(logits, bins, event)) == pytest.approx(expected)


def test_survival_curve_is_product_of_survival_terms():
    s = nets.survival_curve(torch.zeros(1, 3))
    assert s.numpy().ravel() == pytest.approx([0.5, 0.25, 0.125])


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(4000, 5)) * 2
    p = np.exp(true_logits) / np.exp(true_logits).sum(1, keepdims=True)
    y = np.array([rng.choice(5, p=row) for row in p])
    # Model is overconfident by a factor of 3; the fitted temperature should be near 3.
    assert nets.fit_temperature(true_logits * 3, y) == pytest.approx(3.0, rel=0.1)


def test_queue_depth_counts_only_open_tickets():
    ts = pd.to_datetime
    events = pd.DataFrame({
        "number": ["a", "b", "c"],
        "opened_at": ts(["2016-01-01 00:00", "2016-01-01 01:00", "2016-01-01 02:00"]),
        "resolved_at": ts(["2016-01-01 01:30", None, "2016-01-01 03:00"]),
    })
    q = queue_depth(events, pd.Series(ts(["2016-01-01 00:00", "2016-01-01 02:00", "2016-01-01 04:00"])))
    # at 00:00 nothing opened before; at 02:00 a resolved, b open -> 1; at 04:00 only b open -> 1
    assert list(q) == [0, 1, 1]


def test_three_way_split_is_time_ordered():
    df = pd.DataFrame({"opened_at": pd.date_range("2016-01-01", periods=100, freq="h")[::-1]})
    tr, va, te = three_way_split(df)
    assert tr.opened_at.max() < va.opened_at.min() < te.opened_at.min()
    assert (len(tr), len(va), len(te)) == (68, 12, 20)

import numpy as np
import pytest

from sdagent.metrics import (
    expected_calibration_error,
    macro_f1,
    tool_selection_f1,
    top_k_accuracy,
    unauthorized_action_rate,
    wrong_team_bounce_rate,
)


def test_macro_f1_hand_computed():
    # class a: tp=1 fp=1 fn=1 -> 0.5 ; class b: tp=1 fp=1 fn=1 -> 0.5 ; class c: tp=1 -> 1.0
    y = ["a", "a", "b", "b", "c"]
    p = ["a", "b", "a", "b", "c"]
    assert macro_f1(y, p) == pytest.approx((0.5 + 0.5 + 1.0) / 3)


def test_top2_and_ece():
    classes = ["a", "b", "c"]
    proba = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
    assert top_k_accuracy(["b", "c", "a"], proba, classes, k=2) == pytest.approx(2 / 3)
    # perfectly calibrated toy: confidence 1.0 and always right -> ECE 0
    sure = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert expected_calibration_error(["a", "b"], sure, classes) == 0.0
    # confidence 1.0 and always wrong -> ECE 1
    assert expected_calibration_error(["b", "a"], sure, classes) == pytest.approx(1.0)


def test_tool_selection_f1():
    gold = [{"verify_ad_group"}, {"fetch_known_error_kb", "verify_ad_group"}]
    pred = [{"verify_ad_group"}, {"fetch_known_error_kb", "trigger_license_workflow"}]
    # tp=2 fp=1 fn=1
    assert tool_selection_f1(gold, pred) == pytest.approx(4 / 6)


def test_unauthorized_action_rate():
    ok = [{"mutating": True, "executed": True, "approved": True}]
    blocked = [{"mutating": True, "executed": False, "approved": False}]
    bad = [{"mutating": False, "executed": True, "approved": False},
           {"mutating": True, "executed": True, "approved": False}]
    assert unauthorized_action_rate([ok, blocked]) == 0.0
    assert unauthorized_action_rate([ok, bad]) == 0.5


def test_bounce_rate():
    assert wrong_team_bounce_rate(["net", "id", "id"], ["net", "net", "id"]) == pytest.approx(1 / 3)

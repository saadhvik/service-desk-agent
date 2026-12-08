import pandas as pd
import pytest

from sdagent.data import UCI_CREATION_FEATURES, uci_incidents
from sdagent.evaluate import time_split
from sdagent.leakage import assert_no_leakage, change_profile


def _events():
    # Incident A: opens New in group G1, reassigned to G2, SLA flips to false.
    # Incident B: first seen already Active (not a creation snapshot).
    ts = pd.to_datetime
    rows = [
        {"number": "A", "incident_state": "New", "sys_updated_at": ts("2016-03-01 10:00"), "sys_mod_count": 0,
             "assignment_group": "G1", "made_sla": True, "reassignment_count": 0, "closed_at": ts("2016-03-05")},
        {"number": "A", "incident_state": "Resolved", "sys_updated_at": ts("2016-03-02 10:00"), "sys_mod_count": 3,
             "assignment_group": "G2", "made_sla": False, "reassignment_count": 1, "closed_at": ts("2016-03-05")},
        {"number": "B", "incident_state": "Active", "sys_updated_at": ts("2016-03-03 10:00"), "sys_mod_count": 1,
             "assignment_group": "G1", "made_sla": True, "reassignment_count": 0, "closed_at": ts("2016-03-06")},
    ]
    df = pd.DataFrame(rows)
    for c in UCI_CREATION_FEATURES:
        if c not in df:
            df[c] = ts("2016-03-01 09:00") if c == "opened_at" else "x"
    df["resolved_at"] = ts("2016-03-02 10:00")
    return df


def test_labels_come_from_last_event_and_new_only_filter():
    inc = uci_incidents(_events(), new_only=True)
    assert list(inc.index) == ["A"]
    assert inc.loc["A", "label_group"] == "G2"
    assert not inc.loc["A", "label_made_sla"]
    assert inc.loc["A", "label_reassignments"] == 1


def test_backfilled_field_detected():
    prof = change_profile(_events())
    assert prof.loc["closed_at", "changes_after_first_event"] == 0.0
    assert prof.loc["closed_at", "filled_at_first_event"] == 1.0
    assert prof.loc["assignment_group", "changes_after_first_event"] == 0.5


def test_outcome_fields_rejected_as_features():
    with pytest.raises(ValueError, match="Post-creation"):
        assert_no_leakage(["category", "closed_code"])
    with pytest.raises(ValueError, match="allow-list"):
        assert_no_leakage(["category", "something_new"])
    assert_no_leakage(["category", "subcategory"])  # allowed features: no exception


def test_time_split_is_ordered():
    df = pd.DataFrame({"opened_at": pd.date_range("2016-01-01", periods=10, freq="D")[::-1]})
    train, test = time_split(df)
    assert train.opened_at.max() < test.opened_at.min()
    assert len(test) == 2

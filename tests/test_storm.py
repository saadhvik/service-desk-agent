import numpy as np

from sdagent import storm as S


def test_stream_has_labelled_storms_and_decoys():
    tickets, storms = S.make_stream(1, days=10, n_storms=3, n_decoys=2)
    ids = {t.storm_id for t in tickets}
    assert {-1, -2, 0, 1, 2} <= ids and len(storms) == 3
    assert all(s["start"] >= 7 * 1440 for s in storms)
    assert all(tickets[i].t <= tickets[i + 1].t for i in range(len(tickets) - 1))


def test_psi_zero_for_same_distribution_and_positive_for_shift():
    a = np.array([10, 10, 10])
    assert S._psi(a, a) < 1e-9
    assert S._psi(np.array([30, 0, 0]), a) > 0.5


def test_apply_merges_overlapping_windows_and_score_counts():
    sig = [{"t": 100, "lo": 70, "p_volume": 1e-9, "cluster_size": 8, "share": 0.8, "members": [0, 1],
            "window": [0, 1, 2], "psi": 3.0, "drift": 0.2},
           {"t": 105, "lo": 75, "p_volume": 1e-9, "cluster_size": 8, "share": 0.8, "members": [1, 2],
            "window": [0, 1, 2], "psi": 3.0, "drift": 0.2},
           {"t": 500, "lo": 470, "p_volume": 0.5, "cluster_size": 8, "share": 0.8, "members": [3],
            "window": [3], "psi": 3.0, "drift": 0.2}]
    alarms = S.apply(sig, S.Params(rule="drift", drift=0.1, p_volume=1e-3))
    assert len(alarms) == 1 and alarms[0]["members"] == [0, 1, 2]
    tickets = [S.Ticket(80, "a", 0), S.Ticket(81, "b", 0), S.Ticket(82, "c", -1), S.Ticket(490, "d", -1)]
    r = S.score(tickets, [{"storm_id": 0, "start": 75, "size": 2}], alarms, days=14)
    assert r["detected"] == 1 and r["false_alarms"] == 0 and r["median_delay_min"] == 25

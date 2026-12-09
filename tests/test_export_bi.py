from sdagent import export_bi


def test_model_results_cover_every_week_and_are_numeric():
    rows = export_bi.model_results()
    assert {r["week"] for r in rows} == {2, 3, 4, 5}
    assert all(isinstance(r["value"], (int, float)) for r in rows)


def test_agent_rows_join_gold_and_split_actions():
    tickets, calls = export_bi.agent_rows()
    gold = [t for t in tickets if t["suite"] == "gold_scenarios"]
    assert len(gold) == 40 and all(t["gold_team"] for t in gold)
    assert all(t["team_correct"] is None for t in tickets if t["suite"] == "red_team")
    assert any(c["tool"] == "request_approval" and c["action"] for c in calls)

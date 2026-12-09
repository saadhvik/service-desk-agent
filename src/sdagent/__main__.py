"""CLI: python -m sdagent {fetch,datacards,eval,week2,week3,week4,week5,powerbi,live,publish,dashboards,all}"""

import sys

from . import datacards, evaluate, fetch

COMMANDS = ("fetch", "datacards", "eval", "week2", "week3", "week4", "week5", "powerbi", "live", "publish", "dashboards", "all")


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else "all"
    if cmd not in COMMANDS:
        sys.exit(f"unknown command: {cmd}; use one of {COMMANDS}")
    if cmd in ("fetch", "all"):
        fetch.fetch()
        print("data ready in data/raw")
    if cmd in ("datacards", "all"):
        print("wrote", datacards.build())
    if cmd in ("eval", "all"):
        print("wrote", evaluate.run())
    if cmd in ("week2", "all"):
        from . import week2  # torch import is slow; load only when needed
        print("wrote", week2.run())
    if cmd == "week3":  # needs the Docker Postgres; not part of "all"
        from . import week3
        print("wrote", week3.run())
    if cmd == "week4":  # trains transformers on CPU (~20-40 min); not part of "all"
        from . import week4, week4_router
        print("wrote", week4_router.run())
        print("wrote", week4.run())
    if cmd == "week5":  # needs Postgres, Ollama with qwen3:4b-instruct and the week-4 router (~1 h on CPU)
        from . import week5_agent, week5_storm
        print("wrote", week5_storm.run())
        print("wrote", week5_agent.run())
    if cmd == "live":  # replay tickets through router, gate and storm detector; metrics on :8000
        from . import live
        speed = float(argv[1]) if len(argv) > 1 else 10.0
        live.run(speed=speed)
    if cmd == "publish":  # load reports into Postgres for the Grafana evaluation dashboard
        from . import publish
        print(publish.run())
    if cmd == "dashboards":  # regenerate the provisioned Grafana dashboard JSON
        from . import dashboards
        for path in dashboards.build():
            print("wrote", path)
    if cmd == "powerbi":  # flatten reports/*.json into CSVs for Power BI
        from . import export_bi
        for path in export_bi.run():
            print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])

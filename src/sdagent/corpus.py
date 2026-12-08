"""Runbook corpus: fetched at pinned commits so every chunk traces to an exact source version.

Sources (licence checked 2026-12-08):
- prometheus-operator/runbooks, Apache-2.0: alert runbooks for Kubernetes clusters.
- kubernetes/website docs/tasks/debug, CC BY 4.0: troubleshooting guides.
- postgres/postgres src/backend/utils/errcodes.txt, PostgreSQL License: SQLSTATE codes.
- docs/sops/*.md in this repo: IT service desk SOPs written for this project (no public
  source exists for an organisation's internal SOPs). Clearly marked as authored here.
Excluded: awsdocs repos are archived (June 2023) and out of date, which is exactly the
stale-SOP failure this system is meant to prevent.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
from dataclasses import dataclass

from .data import ROOT

CACHE = ROOT / "data" / "raw" / "corpus"
SOP_DIR = ROOT / "docs" / "sops"

PINS = {
    "prometheus-operator/runbooks": "a685d14cf5128bb30e2bf935c3983decd772d885",
    "kubernetes/website": "91e8a7cbcdccfc9139b4fcd967b16710e3fb7f50",
    "postgres/postgres": "5fb7b34d541c397c014164b1467860a1384a5bca",
}
PREFIX = {
    "prometheus-operator/runbooks": "content/runbooks/",
    "kubernetes/website": "content/en/docs/tasks/debug/",
}


@dataclass
class Doc:
    doc_id: str
    title: str
    body: str
    source_url: str
    source_sha: str
    licence: str


def _gh(path: str) -> str:
    return subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def _fetch_file(repo: str, path: str) -> str:
    sha = PINS[repo]
    out = CACHE / repo.replace("/", "__") / sha[:12] / path
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        content = json.loads(_gh(f"repos/{repo}/contents/{path}?ref={sha}"))["content"]
        out.write_text(base64.b64decode(content).decode("utf-8"), encoding="utf-8")
    return out.read_text(encoding="utf-8")


def _list(repo: str) -> list[str]:
    tree = json.loads(_gh(f"repos/{repo}/git/trees/{PINS[repo]}?recursive=1"))["tree"]
    return sorted(t["path"] for t in tree
                  if t["path"].startswith(PREFIX[repo]) and t["path"].endswith(".md")
                  and not t["path"].endswith("_index.md"))


def _strip_front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end > 0:
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"')
            text = text[end + 4:]
    return meta, text.strip()


def _title(meta: dict, body: str, fallback: str) -> str:
    if meta.get("title"):
        return meta["title"]
    m = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
    return m.group(1).strip() if m else fallback


def markdown_docs(repo: str, licence: str) -> list[Doc]:
    docs = []
    for path in _list(repo):
        meta, body = _strip_front_matter(_fetch_file(repo, path))
        name = path.removeprefix(PREFIX[repo]).removesuffix(".md")
        docs.append(Doc(
            doc_id=f"{repo.split('/')[1]}:{name}", title=_title(meta, body, name.split("/")[-1]), body=body,
            source_url=f"https://github.com/{repo}/blob/{PINS[repo]}/{path}", source_sha=PINS[repo], licence=licence,
        ))
    return docs


def postgres_errcode_docs() -> list[Doc]:
    """One document per SQLSTATE class, listing every code in it."""
    repo, path = "postgres/postgres", "src/backend/utils/errcodes.txt"
    text = _fetch_file(repo, path)
    docs, cls, lines = [], None, []

    def flush():
        if cls and lines:
            code = cls[0]
            body = f"PostgreSQL SQLSTATE error class {cls[0]}: {cls[1]}.\n\n" + "\n".join(lines)
            docs.append(Doc(f"postgres:sqlstate-class-{code}", f"SQLSTATE class {code} - {cls[1]}", body,
                            f"https://github.com/{repo}/blob/{PINS[repo]}/{path}", PINS[repo], "PostgreSQL"))

    for line in text.splitlines():
        m = re.match(r"^Section: Class (\w\w) - (.+)$", line)
        if m:
            flush()
            cls, lines = (m.group(1), m.group(2)), []
            continue
        m = re.match(r"^([0-9A-Z]{5})\s+[EWS]\s+(\w+)\s*(\w*)", line)
        if m and cls:
            code, macro, name = m.groups()
            lines.append(f"SQLSTATE {code} {name or macro.removeprefix('ERRCODE_').lower()} ({macro})")
    flush()
    return docs


def sop_docs() -> list[Doc]:
    docs = []
    for p in sorted(SOP_DIR.glob("*.md")):
        meta, body = _strip_front_matter(p.read_text(encoding="utf-8"))
        docs.append(Doc(f"sop:{p.stem}", _title(meta, body, p.stem), body,
                        f"docs/sops/{p.name}", meta.get("version", "1"), "project-authored"))
    return docs


def load_corpus() -> list[Doc]:
    return (markdown_docs("prometheus-operator/runbooks", "Apache-2.0")
            + markdown_docs("kubernetes/website", "CC-BY-4.0")
            + postgres_errcode_docs()
            + sop_docs())

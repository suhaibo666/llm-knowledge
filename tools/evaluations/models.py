"""Model evolution. Offline retrieval by default, explicit live discovery and review."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import re
from urllib.parse import urljoin, urlsplit

from tools.evaluations.run import ROOT, search_index

DOC = ROOT / "docs/research/models"
BASE = DOC / "observed.json"
FAMILIES = ("GLM", "Qwen", "DeepSeek", "MiniMax", "Kimi", "OpenAI", "Gemini", "Claude")
ORGS = ("zai-org", "Qwen", "deepseek-ai", "MiniMaxAI", "moonshotai")
# Static public endpoints only. Never follow links or execute upstream code.
FEEDS = {
    org: f"https://huggingface.co/api/models?author={org}&sort=lastModified"
         "&direction=-1&limit=20&expand[]=sha"
    for org in ORGS
}
FEEDS.update({
    "MiniMax": "https://www.minimax.io/news",
    "OpenAI": "https://deploymentsafety.openai.com/",
    "Gemini": "https://deepmind.google/models/model-cards/",
    "Claude": "https://www.anthropic.com/system-cards",
})
CARD_PATHS = {
    "MiniMax": r"/blog/[^/]+",
    "OpenAI": r"/[a-z0-9-]+",
    "Gemini": r"/models/model-cards/[^/]+",
    "Claude": r"/document/[^/]+",
}


def parse_feed(name, content):
    if name in ORGS:
        result = {}
        for row in json.loads(content):
            if (not re.fullmatch(re.escape(name) + r"/[\w.-]+", row["id"])
                    or not re.fullmatch("[a-f0-9]{40}", row["sha"])):
                raise ValueError("unexpected model or revision")
            result[row["id"]] = row["sha"]
    else:
        from bs4 import BeautifulSoup
        base = FEEDS[name]
        result = {}
        for node in BeautifulSoup(content, "html.parser").select("a[href]"):
            url = urlsplit(urljoin(base, node["href"]))
            path = url.path.rstrip("/")
            if url.netloc == urlsplit(base).netloc and re.fullmatch(CARD_PATHS[name], path):
                result[path] = "link"
    if not result:
        raise ValueError("no entries, check upstream format")
    return dict(sorted(result.items()))


def fetch(name):
    import requests
    response = requests.get(FEEDS[name], timeout=(6, 25))
    response.raise_for_status()
    return parse_feed(name, response.content)


def changes(previous, current):
    for key, revision in current.items():
        if previous.get(key) != revision:
            yield "new" if key not in previous else "revised", key, revision
    for key in previous.keys() - current.keys():
        yield "outside-window", key, previous[key]


def scan(save=False, path=BASE, loader=fetch):
    old = json.loads(path.read_text()) if path.exists() else {}
    observed = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {name: pool.submit(loader, name) for name in FEEDS}
        for name, job in jobs.items():
            try:
                observed[name] = job.result()
            except Exception as err:
                print(name, "unverified", str(err)[:180])
                continue
            print(name, len(observed[name]), FEEDS[name])
            for event in changes(old.get(name, {}), observed[name]):
                print(" ", *event)
    if len(observed) != len(FEEDS):
        print("Incomplete discovery. Retaining prior snapshot.")
        return False
    if save and old != observed:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(observed, indent=2, sort_keys=True) + "\n")
        tmp.replace(path)
    return True


def review(rows, today):
    if not set(FAMILIES) <= rows.keys():
        raise ValueError("missing required family")
    pages = {p.stem: p.read_text() for p in sorted((ROOT / "wiki/01_theory/01_models").rglob("*.md"))
             if p.stem != "index" and "SUPERSEDED" not in p.name}
    search = search_index(pages)
    missed = 0
    cases = [(family, case) for family, row in rows.items()
             for case in [row, *row.get("additional_cases", [])]]
    for family, row in cases:
        body = pages[row["owner"]]
        if not row["evidence"] or not all(anchor in body for anchor in row["evidence"]):
            raise ValueError(f"{family}: source or claim changed, recheck the evidence")
        ranked = [key for key, section in search(row["question"])]
        rank = ranked.index(row["owner"]) + 1 if row["owner"] in ranked else None
        missed += int(rank is None or rank > 3)
        print(family, "rank", rank, row["owner"])
    print("top3", len(cases) - missed, "/", len(cases))
    due = sorted(rows, key=lambda f: (date.fromisoformat(rows[f]["reviewed"]), f))
    for name in due:
        row = rows[name]
        age = (today - date.fromisoformat(row["reviewed"])).days
        if age < 0 or not row["next"].strip():
            raise ValueError(f"{name}: invalid review date or missing research question")
        print("due" if age >= 7 else "queued", name, age, row["next"])
    return not missed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scan", action="store_true", help="read-only public inventory diff")
    group.add_argument("--record", action="store_true", help="refresh observed inventory after triage")
    args = parser.parse_args()
    if args.scan or args.record:
        return scan(args.record)
    return review(json.loads((DOC / "families.json").read_text()), date.today())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)

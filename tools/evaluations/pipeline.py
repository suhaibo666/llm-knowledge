"""Plan bounded research and maintenance from local evidence. Never edits the wiki."""
import argparse
from datetime import date
import json
import re
import sys

from tools.evaluations import daily, run

BASE = run.ROOT / "docs/research/inference"
# An unresolved evidence gap can re-enter research. Upgrades need an explicit decision.
NEXT = {
    "pending": {"ready", "deferred", "decision", "closed"},
    "deferred": {"ready", "deferred", "decision", "closed"},
    "ready": {"integrated", "deferred", "decision", "closed"},
    "decision": {"ready", "closed"},
    "closed": {"ready", "deferred"},
    "integrated": {"ready", "deferred"},
}
SLOTS = ("research", "maintain", "research", "maintain", "research", "maintain", "review")


def inputs(reports, questions, rows, errors):
    work = {}
    for name, body in sorted(reports):
        for card in re.split(r"^## 候选 ", body, flags=re.M)[1:]:
            key = card.partition("\n")[0].strip()
            work[key] = (name[:10], re.search(r"^- 新题 (.+)", card, re.M)[1])
    for row in rows:
        if not row["fused8"]:
            work["gap/" + row["id"]] = ("", questions[row["id"]].prompt)
    for err in errors:
        work["alert/" + err.split()[0]] = ("", err)
    return work


def history(events, root=BASE):
    latest = {}
    for event in events:
        key, state = event["key"], event["state"]
        when = date.fromisoformat(event["date"])
        prev = latest.get(key, {"state": "pending", "date": "0001-01-01"})
        if not re.fullmatch(r"[a-z0-9._-]+/[A-Za-z0-9._/-]+", key):
            raise ValueError(f"无效候选标识 {key}")
        if event["date"] < prev["date"] or state not in NEXT[prev["state"]]:
            raise ValueError(f"{key} 非法流转 {prev['state']} → {state}")
        note = event["note"]
        if not event["reason"].strip() or not re.fullmatch(r"[a-z0-9_-]+\.md", note) or not (root / note).is_file():
            raise ValueError(f"{key} 缺结论或本地研究记录")
        if state == "deferred" and date.fromisoformat(event["retry"]) <= when:
            raise ValueError(f"{key} 缺未来复查日期")
        if state == "ready" and not all(event.get(k, "").strip() for k in ("owner", "baseline", "evidence", "counterexample")):
            raise ValueError(f"{key} 缺正文归属、基线、证据或反例")
        if prev["state"] == "decision" and not event.get("approval"):
            raise ValueError(f"{key} 缺用户裁决依据")
        if state == "integrated" and (event.get("owner") != prev["owner"] or
                                      not event.get("test") or not event.get("checks")):
            raise ValueError(f"{key} 缺同一归属的验收记录")
        latest[key] = event
    return latest


def queue(work, events, today, root=BASE):
    latest = history(events, root)
    result = {"research": [], "maintain": [], "review": [], "urgent": []}
    for key, (stamp, summary) in work.items():
        last = latest.get(key, {})
        if key.startswith("alert/"):
            result["urgent"].append((key, summary))
        elif last.get("state") == "deferred" and last["retry"] <= today.isoformat():
            result["research"].append((key, last["reason"]))
        elif not last and (not stamp or stamp <= today.isoformat()):
            result["research"].append((key, summary))
    for key, last in latest.items():
        if last["state"] == "ready":
            result["maintain"].append((key, last["reason"]))
        elif last["state"] == "decision":
            result["review"].append((key, last["reason"]))
        elif last["state"] == "deferred" and key not in work and last["retry"] <= today.isoformat():
            result["research"].append((key, last["reason"]))
    # Promote due retries and rotate back to retrieval failures even on busy news weeks.
    def rank(pair):
        key = pair[0]
        if key in latest:
            return 0, latest[key]["retry"]
        gap = key.startswith("gap/")
        return (1 if gap == (today.weekday() == 2) else 2), work[key][0]
    result["research"].sort(key=rank)
    result["maintain"].sort(key=lambda pair: latest[pair[0]]["date"])
    return result


def prioritize_topics(todo, topics, events, weekday):
    """Rank by reader question. Keep due retries and Wednesday search failures first."""
    from tools.evaluations.topics import classify

    active = set()
    choices = []
    for topic in topics:
        key = "topic/" + topic["id"]
        if key in events:
            event = events[key]
            active.update(topic["sources"])
            # Older events lack a snapshot. Do not reopen historical topics without a delta.
            if event["state"] == "integrated" and "sources" in event:
                added = sorted(set(topic["sources"]) - set(event["sources"]))
                if added:
                    choices.append((-sum(topic["scores"].values()), key,
                                    "复核新增来源 " + ", ".join(added) + "：" + topic["question"]))
            continue
        score, status = classify(topic)
        if status not in ("可建专题", "优先深研"):
            continue
        members = [s for s in topic["sources"] if s not in events]
        if not members:
            continue
        choices.append((-score, key, topic["question"]))
        active.update(members)
    pending = [(k, q) for k, q in todo["research"] if k not in active or k in events]
    first = [(k, q) for k, q in pending if k in events or (weekday == 2 and k.startswith("gap/"))]
    todo["research"] = (first + [(key, q) for _, key, q in sorted(choices)]
                        + [item for item in pending if item not in first])


def choose_slot(day, todo, done):
    slot = SLOTS[day.weekday()]
    if todo["urgent"]:
        return "urgent"
    if slot == "review":
        return slot
    if done:
        return "idle"
    if todo[slot]:
        return slot
    other = "maintain" if slot == "research" else "research"
    return other if todo[other] else "idle"


def valid_owner(key, event, paths):
    owner = event["owner"]
    if owner in paths:
        return True
    if event["state"] != "ready" or not key.startswith("topic/"):
        return False
    # A new single-page owner may be reserved before the writing slot.
    if len(owner) != 3 or owner[0] not in run.DOMAINS or not owner[1:].isdigit():
        return False
    name = event.get("planned_file", "")
    return bool(re.fullmatch(owner[1:] + r"_[a-z0-9_]+_(analysis|guide|deepdive|comparison)\.md", name))


def impact(paths, changes):
    # Never infer a semantic change from a basename match. Accept both paths of a rename.
    hits = {}
    for key, path in paths.items():
        text = run.visible(path.read_text(encoding="utf8"))
        matched = [term for term in changes if term in text]
        if matched:
            hits[key] = matched
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--impact", nargs="+", help="变更前后仓库相对路径或限定符号")
    args = parser.parse_args()
    paths = run.corpus()
    if args.impact:
        hits = impact(paths, args.impact)
        for k, terms in hits.items():
            print(paths[k].relative_to(run.ROOT), *terms)
        missing = set(args.impact) - {t for terms in hits.values() for t in terms}
        for term in sorted(missing):
            print("无字面命中，需检查改名、间接调用与覆盖缺口", term)
        return 0
    questions = run.parse((run.DOC / "questions.md").read_text(encoding="utf8"))
    reports = [(p.name, p.read_text(encoding="utf8"))
               for p in sorted(daily.DIR.glob("????-??-??.md"))]
    invalid = daily.audit(reports, questions)
    if invalid:
        raise ValueError("\n".join(invalid))
    rows, errors = run.evaluate(questions, paths)
    events = [json.loads(line) for line in (BASE / "events.jsonl").read_text(encoding="utf8").splitlines()
              if line.strip() and not line.startswith("#")]
    events = [e for e in events if date.fromisoformat(e["date"]) <= args.date]
    work = inputs(reports, questions, rows, errors)
    todo = queue(work, events, args.date)
    topics = json.loads((BASE / "topics.json").read_text(encoding="utf8"))
    prioritize_topics(todo, topics, history(events), args.date.weekday())
    done = [e for e in events if e["date"] == args.date.isoformat()]
    slot = choose_slot(args.date, todo, done)
    print(args.date, "阶段", slot, "今日已记", len(done), "优先处理证据报警")
    for stage, items in todo.items():
        print(stage, len(items))
        for key, description in items:
            print(" ", key, description)
    # The ledger is historical. Check active integrations against actual questions and pages.
    for key, event in history(events).items():
        if event["state"] in ("ready", "integrated") and not valid_owner(key, event, paths):
            errors.append(f"{key} 正文归属失效")
        if event["state"] == "integrated":
            q = questions.get(event["test"])
            if q is None or event["owner"] not in q.owners:
                errors.append(f"{key} 回归题未关联正文")
    for err in errors:
        print(err, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, OSError) as exc:
        sys.exit(f"研究台账检查失败 {exc}")

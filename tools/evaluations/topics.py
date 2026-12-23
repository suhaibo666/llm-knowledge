"""Rank reviewed questions, surface unseen radar sources and validate published routes."""
import json
import re
import sys

from tools.evaluations import daily, run
from tools.evaluations.pipeline import BASE, history

AXES = {"impact", "gap", "evidence", "test"}


def classify(topic):
    scores = topic["scores"]
    if set(scores) != AXES or any(type(x) is not int or x not in range(3) for x in scores.values()):
        raise ValueError(f"{topic['id']} 评分需要四个 0–2 的整数")
    total = sum(scores.values())
    if not scores["gap"] or not scores["impact"]:
        return total, "复用或停止"
    if total >= 7 and scores["evidence"] == 2 and scores["test"] and len(topic["sources"]) >= 2:
        return total, "可建专题"
    return total, "优先深研" if total >= 6 else "观察"


def check(topics, sources, paths, questions, events, courses=run.ROOT / "wiki/courses"):
    ranked, covered, ids = [], set(), set()
    for topic in topics:
        key = topic["id"]
        if key in ids or not re.fullmatch(r"[a-z0-9-]+", key):
            raise ValueError(f"专题标识重复或不合法 {key}")
        ids.add(key)
        if not all(topic.get(k, "").strip() for k in ("question", "gap", "evidence", "counterexample", "next")):
            raise ValueError(f"{key} 缺立项理由或反例")
        members = topic["sources"]
        if not members or len(set(members)) != len(members) or set(members) - sources:
            raise ValueError(f"{key} 来源缺失或重复")
        covered.update(members)
        score, action = classify(topic)
        event = events.get("topic/" + key, {})
        state = event.get("state")
        if state in ("ready", "integrated") and action != "可建专题":
            raise ValueError(f"{key} 缺建题证据")
        if state == "integrated":
            owner, route, tests = topic["owner"], topic["route"], topic["tests"]
            if owner != event["owner"] or owner not in paths or not re.fullmatch("[a-z0-9_]+", route):
                raise ValueError(f"{key} 缺有效归属或导读")
            text = (courses / (route + ".md")).read_text(encoding="utf8")
            links = {s.rsplit("/", 1)[-1] for s in re.findall(r"\[\[([^|#\]]+)", text)}
            if paths[owner].stem not in links or len(links) < 3:
                raise ValueError(f"{key} 导读未指向正文或缺少关联页")
            if len(set(tests)) < 2 or event["test"] not in tests:
                raise ValueError(f"{key} 至少需要两道相异的回归题")
            for test in tests:
                if test not in questions or owner not in questions[test].owners:
                    raise ValueError(f"{key} 回归题未覆盖归属 {test}")
            action = "已归档正文"
        elif state:
            action = state
        ranked.append((score, key, action, topic["question"], topic["next"]))
    missing = {k[6:] for k in events if k.startswith("topic/")} - ids
    if missing:
        raise ValueError(f"缺少专题记录 {sorted(missing)}")
    return sorted(ranked, key=lambda r: (-r[0], r[1])), sources - covered


def source_keys(reports, primary):
    # A focused investigation can revisit older evidence without labelling it as daily news.
    news = {key for _, body in reports for key in re.findall(r"^## 候选 (.+)$", body, re.M)}
    seen = set()
    for key, record in primary.items():
        if not re.fullmatch(r"[a-z0-9][a-z0-9._/-]+", key) or key in news:
            raise ValueError(f"专项来源标识冲突 {key}")
        url = record["url"]
        if url in seen or not re.fullmatch(r"https://[^\s]+", url):
            raise ValueError(f"专项链接重复或无效 {key}")
        if not record["locator"].strip() or not record["scope"].strip():
            raise ValueError(f"缺专项证据位置或边界 {key}")
        seen.add(url)
    return news | set(primary)


def main():
    reports = [(p.name, p.read_text(encoding="utf8")) for p in sorted(daily.DIR.glob("????-??-??.md"))]
    qs = run.parse((run.DOC / "questions.md").read_text(encoding="utf8"))
    errors = daily.audit(reports, qs)
    if errors:
        raise ValueError("\n".join(errors))
    sources = source_keys(reports, json.loads((BASE / "primary.json").read_text(encoding="utf8")))
    events = history([json.loads(line) for line in (BASE / "events.jsonl").read_text().splitlines() if line.strip()])
    topics = json.loads((BASE / "topics.json").read_text(encoding="utf8"))
    ranked, unseen = check(topics, sources, run.corpus(), qs, events)
    for row in ranked:
        print(*row)
    for key in sorted(unseen):
        print("待归类", key)
    return int(bool(unseen))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyError, ValueError, OSError) as exc:
        sys.exit(f"专题检查失败 {exc}")
